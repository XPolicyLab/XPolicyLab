"""Public robot geometry, rigid motion synthesis and read-only native path previews."""
from copy import deepcopy
import os
import json
import numpy as np
from scipy.spatial.transform import Rotation
from .grasp import _approach_axes, _site, closure_blocked, distal_hand_envelope_in_site, grasp_advice, projected_width
from .store import wrist
from .attachment import contact_conflict
from .validation import half_extents, independent, unverified_pose, usable
from twin_rua.services.environment.client import EnvironmentRequestError
from twin_rua.services.environment.contracts import RequestRejected
from twin_rua.tools.gripper.provider import MAX_PREVIEW_CANDIDATES

MOVE_OPTIONS=('profile','max_steps','position_tolerance_m','orientation_tolerance_rad')
TOP_DOWN=[0.,np.pi/2,0.]
PROFILE_NOTE = (
    "Execute move using the returned move/moves/stage_move_options or verified_move_options. "
    "Keep default profile tolerances unless measured physical clearance genuinely requires stricter accuracy; "
    "re-preview any changed profile or tolerance, and after a rejection revise pose or approach rather than relaxing accuracy."
)

def _effective_move_options(episode, move_options):
    from twin_rua.tools.gripper.contracts import motion_profiles

    meta = getattr(getattr(getattr(episode, "description", None), "environment", None), "metadata", None) or {}
    profiles = motion_profiles(meta.get("motion_profiles"))
    prof_name = move_options.get("profile", "standard")
    params = profiles[prof_name]
    pos_tol = float(move_options.get("position_tolerance_m", params.position_tolerance_m))
    ori_tol = float(move_options.get("orientation_tolerance_rad", params.orientation_tolerance_rad))
    max_steps = int(move_options.get("max_steps", 24))
    verified = {
        "profile": prof_name,
        "max_steps": max_steps,
        "position_tolerance_m": pos_tol,
        "orientation_tolerance_rad": ori_tol,
    }
    copy_opts = {"profile": prof_name, "max_steps": max_steps}
    if "position_tolerance_m" in move_options:
        copy_opts["position_tolerance_m"] = pos_tol
    if "orientation_tolerance_rad" in move_options:
        copy_opts["orientation_tolerance_rad"] = ori_tol
    return verified, copy_opts

def _candidates(state, targets, *, grasp=False, opening_models=None, arms=None, **move_options):
    rows = []
    for arm in (state.arms if arms is None else arms):
        for target in targets:
            row = {"arm": arm, "pose": target}
            if grasp:
                model = (opening_models or {}).get(arm)
                if model:
                    row["gripper_opening_m"] = model["max_opening_m"]
                elif not opening_models:
                    row["gripper"] = 1.0
            rows.append({"targets": [row], **move_options})
    return rows

def _rotation(row):
    return Rotation.from_quat(row.get('quaternion_wxyz', [1, 0, 0, 0]), scalar_first=True).as_matrix()

def _usable_receiver(row):
    if usable(row):
        return True
    if (not row or row.get('merged_into') or row.get('admission', {}).get('state') == 'rejected'
            or not row.get('pose_valid', True) or row.get('edge_censored')
            or row.get('tracking') in ('lost', 'uncertain', 'occluded', 'historical')
            or not row.get('visible_cameras') or row.get('quality') not in ('conditional', 'fit')):
        return False
    has_mv = bool(row.get('multiview_depth') or len(row.get('views') or {}) >= 2
                  or (row.get('asset') or {}).get('status') == 'supported')
    size = row.get('size_m')
    return bool(has_mv and row.get('thickness_uncertain') and isinstance(size, (list, tuple))
                and len(size) == 3 and min(size) > 0 and size[2] >= .015)

def _is_axisymmetric_upright(row, size, rotation):
    if not row or not (row.get('family') in ('cylinder', 'frustum', 'ellipsoid') or row.get('rounded_silhouette')):
        return False
    if abs(float(rotation[2, 2])) < .92 or not size.any():
        return False
    return bool(max(size[:2]) <= 1.25 * max(min(size[:2]), 1e-6))

def _placement_detail(request, rows, size, rotation, row=None):
    if goal := request.get('place_pose'):
        return (np.array(goal[:3]), Rotation.from_euler('xyz', goal[3:]).as_matrix() @ rotation.T), None
    if 'receiver_uid' not in request:
        return None, None
    receiver = rows.get(request.get('receiver_uid'))
    if not receiver:
        return None, 'receiver_not_found'
    if receiver.get('identity_state') == 'unresolved':
        return None, 'receiver_identity_unresolved'
    geom_qual = (receiver.get('asset') or {}).get('geometry_quality', 'fit')
    mv_qual_ok = geom_qual in ('conditional', 'fit') or (
        receiver.get('multiview_depth') and receiver.get('quality') in ('conditional', 'fit')
    )
    if not _usable_receiver(receiver) or not mv_qual_ok:
        return None, 'receiver_single_view_or_unverified_geometry'
    try:
        center = np.array(receiver.get('xyz_m'), float)
        extent = np.asarray(receiver.get('size_m'), float)
        axes = _rotation(receiver)
    except (ValueError, TypeError):
        return None, 'receiver_invalid_geometry'
    if (center.shape != (3,) or extent.shape != (3,) or not np.isfinite([center, extent]).all()
            or min(extent) <= 0 or axes.shape != (3, 3) or not np.isfinite(axes).all()):
        return None, 'receiver_invalid_geometry'
    mode = request.get('place_mode', 'on_top')
    axisym_keep = mode in ('on_top', 'inside') and _is_axisymmetric_upright(row, size, rotation) and abs(float(axes[2, 2])) >= .92
    goal = rotation if (mode == 'on_top' or axisym_keep) else axes
    if mode == 'inside' and not axisym_keep and max(size) > 1.5 * np.median(size):
        # Put the longest local dimension along the receiver's vertical axis.
        goal = np.roll(axes, int(np.argmax(size)) - 2, axis=1)
    if mode != 'align':
        top_z = center[2] + abs(axes[2]) @ extent / 2
        half = abs(goal[2]) @ size / 2
        center[2] = top_z + (max(.015, half) if mode == 'inside' else half)
    center[2] += request.get('place_z_clearance_m', 0.)
    return (center, goal @ rotation.T), None

def _placement(request, rows, size, rotation, row=None):
    return _placement_detail(request, rows, size, rotation, row=row)[0]

def _pregrasp_standoff_m(row: dict, *, snapshot_id=None, cameras=None) -> float:
    """Keep extra entry clearance unless the current pose and shape have multi-view support."""
    quality = row.get('quality')
    if (quality not in ('conditional', 'fit')
            or row.get('merged_into')
            or row.get('admission', {}).get('state') == 'rejected'
            or row.get('pose_valid') is not True or row.get('tracking') not in ('tracked', 'refitted')
            or unverified_pose(row) or row.get('contact_after_sighting') or row.get('fit_failures')
            or row.get('status') in ('coarse', 'weak', 'uncertain', 'unreconstructed', 'provisional', 'rejected')
            or row.get('uncertain') or row.get('depth_uncertain')
            or row.get('edge_censored') or row.get('thickness_uncertain')):
        return .050
    views = row.get('views') or row.get('cameras') or {}
    visible = row['visible_cameras'] if 'visible_cameras' in row else views
    if not isinstance(visible, (dict, list, tuple, set)) or not all(isinstance(n, str) and n for n in visible):
        return .050
    names = set(visible)
    if len(names) < 2 or (cameras is not None and not independent(cameras, names)):
        return .050
    if cameras is None and not row.get('multiview_depth') and len(names.intersection(views)) < 2:
        return .050
    if snapshot_id is not None and row.get('measurement_snapshot') != snapshot_id:
        return .050
    asset = row.get('asset') or {}
    if asset.get('status') not in (None, 'supported'):
        return .050
    if asset.get('geometry_quality', quality) not in ('fit', 'conditional'):
        return .050
    rms = row.get('pose_rms_px', row.get('rms_px'))
    if isinstance(rms, (bool, np.bool_)):
        return .050
    try:
        rms = float(rms)
    except (TypeError, ValueError):
        return .050
    if not np.isfinite(rms) or not 0 <= rms <= 3:
        return .050
    return .030

def _snapshot_standoff_m(episode, row: dict) -> float:
    latest = getattr(episode, 'latest_snapshot', None) or {}
    sid = getattr(getattr(episode, 'state', None), 'snapshot_id', None) or latest.get('snapshot_id')
    frame = getattr(getattr(episode, 'twin', None), 'prior', None) or {}
    cameras = frame.get('public', {}).get('cameras') if frame.get('sid') == sid else None
    return _pregrasp_standoff_m(row, snapshot_id=sid, cameras=cameras)

def _grasp_targets(episode, rows, request, *, goal_override=None):
    row = rows[request['uid']]
    standoff = _snapshot_standoff_m(episode, row)
    center = np.array(row['xyz_m'], float)
    size = np.array(row.get('size_m') if row.get('size_m') is not None else [0]*3, float)
    try:
        rotation = _rotation(row)
    except (ValueError, TypeError):
        rotation = np.eye(3)
    goal = goal_override if goal_override is not None else _placement(request, rows, size, rotation, row=row)
    support = row.get('support_z_m')
    if support is None:
        support = getattr(episode.twin, 'table_support_z_m', None)
    default_axes = _approach_axes(request.get('approach', [0, 0, -1]))
    approach = default_axes[:, 0]

    # The minimum projected box width occurs normal to a projected edge.
    def width(y):
        return projected_width(row, y @ rotation, size)

    def narrowest_closing(direction):
        edges = np.cross(direction, rotation.T)
        return min((y / np.linalg.norm(y) for y in edges if np.linalg.norm(y) > 1e-6), key=width)

    jaw = narrowest_closing([0, 0, 1])
    across = np.cross([0, 0, 1], jaw)
    height = abs(rotation[2]) @ size
    long_axis = size.argmax()
    hands = (getattr(episode.twin, 'robot', None) or {}).get('arms', {})
    models = {
        arm: (episode.reach_tools.opening_models or {}).get(arm)
        or hands.get(arm, {}).get('hand', {}).get('opening_model', {})
        for arm in episode.state.arms
    }
    # Reserve 5 mm of clearance to the palm, about 65 mm behind the grasp site.
    allow_side_entry = ('approach' not in request and abs(rotation[2, long_axis]) > .9
                        and height >= 1.8 * np.median(np.delete(size, long_axis))
                        and width(jaw) / 2 <= .060)
    # Approach along the narrower span only if the jaws can close across the wider span.
    swap = (allow_side_entry and height / 2 > .055 + 1e-12 and width(across) > width(jaw) + 1e-12
            and all(width(across) <= model.get('max_opening_m', 0.) + 1e-12 for model in models.values()))
    if swap:
        jaw, across = across, -jaw
    options = [(approach, jaw)]
    if goal and abs(goal[1][2, 2]) < .5 and approach[2] < -.99:
        options.append((approach - goal[1][2], jaw))
    if not swap and size.any() and width(across) <= 1.15 * width(jaw):
        options.append((approach, across))
    if goal:
        options.append((approach, -jaw))
    top_down = approach[2] <= -.85 and size.any()
    if not top_down:
        closing = default_axes[:, 1]
        # An oblique approach can keep its direction and close perpendicular to a projected edge.
        if abs(approach[2]) > 1e-6 and all(width(closing) > m.get('max_opening_m', np.inf) + 1e-12
                                         for m in models.values()):
            closing = narrowest_closing(approach)
        options = [(approach, closing)]

    def finger_bounds(axes):
        site, openings = center.copy(), {}
        supported = support is not None and top_down
        if supported:
            site[2] = max(support + .005, center[2] - .15 * height)
        span = width(axes[:, 1])
        tip_below_tcp = 0.0
        for arm, model in models.items():
            hand = hands.get(arm, {}).get('hand', {})
            maximum = model.get('max_opening_m', np.inf)
            if span > maximum + 1e-12:
                continue
            gap = float(np.clip(span + .014, model.get('min_opening_m', 0), maximum)) if size.any() else maximum
            openings[arm] = gap if np.isfinite(gap) else None
            geometry = hand.get('contact_geometry', {})
            pregrasp_gaps = [openings[arm] or 0]
            if np.isfinite(maximum):
                pregrasp_gaps.append(float(maximum))
            for finger in geometry.get('fingers', {}).values():
                tpg = np.asarray(finger.get('translation_per_gap_m', [0]*3))
                ref_gap = geometry.get('reference_opening_m', 0)
                shift = tpg * ((openings[arm] or 0) - ref_gap)
                segments = finger.get('finger_segments_m') or [finger.get('finger_bounds_m')]
                for i, bounds in enumerate([finger.get('pad_bounds_m'), *segments]):
                    if bounds is None:
                        continue
                    arr_bounds = np.asarray(bounds)
                    heights = (arr_bounds + shift) * axes[2]
                    min_z = float(heights.min(axis=0).sum())
                    tip_below_tcp = max(tip_below_tcp, max(0.0, -min_z))
                    for pg in pregrasp_gaps[1:]:
                        pg_heights = (arr_bounds + tpg * (pg - ref_gap)) * axes[2]
                        tip_below_tcp = max(tip_below_tcp, max(0.0, -float(pg_heights.min(axis=0).sum())))
                    if not supported:
                        continue
                    # On thin geometry the safe tip floor can exceed the center.
                    site[2] = max(site[2], support + .005 - min_z)
                    if i == 0:
                        site[2] = max(site[2], center[2] - heights.max(axis=0).sum())
        return site, openings, tip_below_tcp

    plans = []
    for direction, closing in options[:4]:
        if abs(direction[2]) < .999 * np.linalg.norm(direction) and np.cross(direction, closing)[2] < 0:
            closing = -closing
        axes = _approach_axes(direction, closing)
        x, y = axes[:, 0], axes[:, 1]
        site, openings, tip_below_tcp = finger_bounds(axes)
        if not openings and 'approach' not in request:
            continue
        if allow_side_entry and center[2] + height / 2 - site[2] > .055:
            if direction is not approach:
                continue  # Skip the tilted alternative for a sideways placement.
            if width(np.cross(y, [0, 0, 1])) / 2 <= .060:
                axes = _approach_axes(np.cross(y, [0, 0, 1]), y)
                x = axes[:, 0]
                site, openings, tip_below_tcp = finger_bounds(axes)
        pregrasp_standoff = standoff
        if x[2] <= -.85:
            # All top-down grasps need palm clearance, regardless of side-entry eligibility.
            site[2] = max(site[2], center[2] + height / 2 - .055)
            # Guarantee pregrasp fingertips clear the object's top before descending.
            top_clear_z = center[2] + height / 2 + tip_below_tcp + .020
            pregrasp_standoff = max(standoff, (top_clear_z - site[2]) / abs(float(x[2])))
        place = []
        if goal:
            # Apply the same rigid transform to both the site offset and its axes.
            xyz, delta = goal
            end = xyz + delta @ (site - center)
            placed_axes = delta @ axes
            # A hover entry descends vertically for container/on_top receiver placement even if the held site faces sideways.
            vertical_hover = (
                request.get('place_mode') == 'inside'
                or ('receiver_uid' in request and request.get('place_mode', 'on_top') == 'on_top')
                or (placed_axes[2, 0] > -.5 and (delta @ rotation)[2, 2] > .85)
            )
            entry = np.array([0., 0., -1.]) if vertical_hover else placed_axes[:, 0]
            place = [_site(end - .06 * entry, placed_axes), _site(end, placed_axes)]
        plans.append((_site(site, axes), _site(site - pregrasp_standoff * x, axes), openings, place, pregrasp_standoff))
    return plans

def _preview_without_lift(tools, moves):
    import inspect
    fn = tools.preview_candidates
    try:
        params = inspect.signature(fn).parameters.values()
        supports = any(p.kind is inspect.Parameter.VAR_KEYWORD or p.name == 'include_post_release_lift'
                       for p in params)
    except (TypeError, ValueError):
        supports = False
    return fn(moves, include_post_release_lift=False) if supports else fn(moves)

def _coupled(episode, picks, reports, options, *, place_reason=None, stage_opts_by_pick=None, preferred_arm=None,
             target_well_reconstructed=None):
    def margin(arm, *endpoints):
        return min(r.get('targets', {}).get(arm, {}).get('min_margin_rad') or 0 for r in endpoints)

    explicit_prec = any(k in options for k in ('profile', 'position_tolerance_m', 'orientation_tolerance_rad'))
    preplace_opts = dict(options) if explicit_prec else {**options, 'profile': 'standard'}
    place_opts = dict(options) if explicit_prec else {**options, 'profile': 'approach'}

    ranked = []
    for i, (arm, (target, retreat, gaps, place, standoff)) in enumerate(picks):
        well_reconstructed = (standoff == .030) if target_well_reconstructed is None else bool(target_well_reconstructed)
        grasp, pre = reports[i], reports[len(picks) + i]
        if arm not in gaps or not (grasp['feasible'] and pre['feasible']):
            continue
        if closure_blocked(grasp, arm):
            continue
        lift = [target[0], target[1], round(float(target[2]) + .08, 5), *target[3:]]
        plan = dict(arm=arm, grasp_pose=target, pregrasp_pose=retreat, lift_pose=lift,
                    pregrasp_standoff_m=round(standoff, 4), target_well_reconstructed=well_reconstructed,
                    recommended_opening_m=gaps[arm], place_verified=False,
                    next_step='grasp_lift_then_reobserve_for_placement')
        if stage_opts_by_pick is not None and i < len(stage_opts_by_pick):
            plan['stage_move_options'] = deepcopy(stage_opts_by_pick[i])
            plan['verified_move_options'] = deepcopy(stage_opts_by_pick[i]['grasp'])
        if grasp.get('entry_from_pregrasp'):
            plan['entry_from_pregrasp'] = True
        if place_reason:
            plan['place_rejection_reason'] = place_reason
        ranked.append((margin(arm, grasp, pre), plan, place))
    ranked.sort(key=lambda entry: -entry[0])
    moves = []
    for _, p, place in ranked:
        if len(place) == 2:
            moves.append(dict(targets=[dict(arm=p['arm'], pose=place[0])], **preplace_opts))
            moves.append(dict(targets=[dict(arm=p['arm'], pose=place[1])], **place_opts))
        else:
            moves.extend(dict(targets=[dict(arm=p['arm'], pose=t)], **place_opts) for t in place)
    verified = []
    fallback = list(ranked[:1])
    if preferred_arm is not None and (not fallback or fallback[0][1].get('arm') != preferred_arm):
        if pref_entry := next((entry for entry in ranked if entry[1].get('arm') == preferred_arm), None):
            fallback.append(pref_entry)
    if moves:
        try:
            results = _preview_without_lift(episode.reach_tools, moves)['results']
        except EnvironmentRequestError as exc:
            if exc.error.code != 'request_rejected' or exc.execution_uncertain:
                raise
            results = []
        except RequestRejected:
            results = []
        for (score, plan, place), before, end in zip(ranked, results[::2], results[1::2]):
            if before['feasible'] and end['feasible']:
                plan.pop('next_step', None)
                plan.pop('place_rejection_reason', None)
                lift_z = max(float(plan['lift_pose'][2]), float(place[0][2]))
                plan['lift_pose'] = [plan['grasp_pose'][0], plan['grasp_pose'][1], round(lift_z, 5), *plan['grasp_pose'][3:]]
                plan.update(preplace_pose=place[0], place_pose=place[1], post_release_pose=list(place[0]), place_verified=True)
                if 'stage_move_options' in plan:
                    plan['stage_move_options']['preplace'] = _effective_move_options(episode, preplace_opts)[0]
                    plan['stage_move_options']['place'] = _effective_move_options(episode, place_opts)[0]
                verified.append((min(score, margin(plan['arm'], before, end)), plan))
        return verified, fallback, bool(results)
    return verified, fallback, False

def _find_table_relay(episode, rows, request, pick_plan, options):
    """Search an unobstructed central tabletop relay pose reachable by pick_arm and the opposite arm."""
    if not rows or request.get('uid') not in rows or len(episode.state.arms) < 2:
        return None
    row = rows[request['uid']]
    pick_arm = pick_plan['arm']
    other_arm = next((a for a in episode.state.arms if a != pick_arm), None)
    if other_arm is None:
        return None
    size = np.array(row.get('size_m') if row.get('size_m') is not None else [.04]*3, float)
    if not np.isfinite(size).all() or min(size) <= 0:
        size = np.array([.04, .04, .04])
    try:
        rotation = _rotation(row)
    except (ValueError, TypeError):
        rotation = np.eye(3)
    table_z = getattr(episode.twin, 'table_support_z_m', None)
    if table_z is None:
        table_z = row.get('support_z_m')
    if table_z is None:
        table_z = float(row['xyz_m'][2]) - float(abs(rotation[2]) @ size) / 2
    half_h = float(abs(rotation[2]) @ size) / 2
    he = abs(rotation) @ size / 2
    obj_rpy = Rotation.from_matrix(rotation).as_euler('xyz')
    goal_xy = None
    if 'place_pose' in request:
        goal_xy = np.asarray(request['place_pose'][:2], float)
    elif (rec := rows.get(request.get('receiver_uid'))) and 'xyz_m' in rec:
        goal_xy = np.asarray(rec['xyz_m'][:2], float)
    if goal_xy is None or not (
        float(row['xyz_m'][0]) * float(goal_xy[0]) < -0.002
        or abs(float(row['xyz_m'][0]) - float(goal_xy[0])) >= 0.22
    ):
        return None
    mid_y = float(np.clip(((row['xyz_m'][1] + goal_xy[1]) / 2) if goal_xy is not None else row['xyz_m'][1], -.18, .18))
    y_grid = [round(mid_y, 3), 0.0, -0.08, 0.08, -0.15, 0.15]
    x_grid = [0.0, -0.04, 0.04]
    obstacles = []
    for uid, other in rows.items():
        if uid == request['uid'] or other.get('merged_into') or other.get('held_by') or 'xyz_m' not in other or unverified_pose(other):
            continue
        osize = np.asarray(other.get('size_m') if other.get('size_m') is not None else [.06, .06, .06], float)
        if osize.shape != (3,) or not np.isfinite(osize).all() or min(osize) <= 0:
            osize = np.array([.06, .06, .06])
        try:
            orot = _rotation(other)
        except (ValueError, TypeError):
            orot = np.eye(3)
        ohe = abs(orot) @ osize / 2
        obstacles.append((np.asarray(other['xyz_m'][:2], float), (float(ohe[0]), float(ohe[1]))))
    grasp_axes = Rotation.from_euler('xyz', pick_plan['grasp_pose'][3:]).as_matrix()
    site_offset = np.subtract(pick_plan['grasp_pose'][:3], row['xyz_m'])
    cands = []
    seen_xy = set()
    for rx in x_grid:
        for ry in y_grid:
            key = (round(rx, 3), round(ry, 3))
            if key in seen_xy:
                continue
            seen_xy.add(key)
            if any(abs(rx - float(o_xy[0])) < float(he[0]) + ox_he + .025
                   and abs(ry - float(o_xy[1])) < float(he[1]) + oy_he + .025
                   for o_xy, (ox_he, oy_he) in obstacles):
                continue
            rz = float(table_z) + half_h + .004
            relay_end = np.array([rx, ry, rz]) + site_offset
            pre = _site(relay_end + np.array([0., 0., .06]), grasp_axes)
            end = _site(relay_end, grasp_axes)
            other_pick = [rx, ry, float(end[2]), *TOP_DOWN]
            cands.append(([round(rx, 4), round(ry, 4), round(rz, 4),
                           round(float(obj_rpy[0]), 5), round(float(obj_rpy[1]), 5), round(float(obj_rpy[2]), 5)],
                          pre, end, other_pick))
            if len(cands) >= 2:
                break
        if len(cands) >= 2:
            break
    if not cands:
        return None
    explicit_prec = any(k in options for k in ('profile', 'position_tolerance_m', 'orientation_tolerance_rad'))
    pre_opts = dict(options) if explicit_prec else {**options, 'profile': 'standard'}
    place_opts = dict(options) if explicit_prec else {**options, 'profile': 'approach'}
    batch = []
    for _, pre, end, other_pick in cands:
        batch.append(dict(targets=[dict(arm=pick_arm, pose=pre)], **pre_opts))
        batch.append(dict(targets=[dict(arm=pick_arm, pose=end)], **place_opts))
        batch.append(dict(targets=[dict(arm=other_arm, pose=other_pick)], **options))
    if len(batch) > MAX_PREVIEW_CANDIDATES:
        batch = batch[:6]
        cands = cands[:2]
    try:
        res = episode.reach_tools.preview_candidates(batch)['results']
    except EnvironmentRequestError as exc:
        if exc.error.code != 'request_rejected' or exc.execution_uncertain:
            raise
        return None
    except RequestRejected:
        return None
    for idx, (obj_pose, pre, end, _) in enumerate(cands):
        r_pre, r_end, r_other = res[3 * idx], res[3 * idx + 1], res[3 * idx + 2]
        if (r_pre.get('feasible') and r_end.get('feasible') and r_other.get('feasible')
                and not closure_blocked(r_other, other_arm)):
            pre_eff = _effective_move_options(episode, pre_opts)[0]
            place_eff = _effective_move_options(episode, place_opts)[0]
            return dict(
                suggested_relay_object_pose=obj_pose,
                stage1_relay_plan=dict(
                    arm=pick_arm,
                    preplace_pose=pre,
                    place_pose=end,
                    post_release_pose=list(pre),
                    relay_handover_to_arm=other_arm,
                    stage_move_options={'preplace': pre_eff, 'place': place_eff},
                    verified_move_options=deepcopy(place_eff),
                ),
            )
    return None

def _preview_grasps(episode, plans, options, *, rows=None, request=None, place_reason=None):
    state, tools = episode.state, episode.reach_tools
    width = max(1, MAX_PREVIEW_CANDIDATES // max(1, 2 * len(state.arms)))
    reports = {arm: [] for arm in state.arms}
    targets, verified, pickups = [], [], []
    any_place_evaluated = False
    explicit_prec = any(k in options for k in ('profile', 'position_tolerance_m', 'orientation_tolerance_rad'))
    pre_opts = dict(options) if explicit_prec else {**options, 'profile': 'standard'}
    place_opts = dict(options) if explicit_prec else {**options, 'profile': 'approach'}
    first_default_grasp = None
    result = dict(executed_native_steps=0, reason='grasp_span_exceeds_opening')
    for i in range(0, len(plans), width):
        group = plans[i:i + width]
        picks = [(arm, p) for arm in state.arms for p in group]
        poses = [p[0] for p in group]
        targets.extend(poses)
        moves = _candidates(state, poses, grasp=True, opening_models=tools.opening_models, **options)
        stage_opts_by_pick = []
        batch = moves.copy()
        for move, (arm, (_, retreat, gaps, _, _)) in zip(moves, picks, strict=True):
            # The final entry is a contact approach even with a high pregrasp.
            grasp_opts = dict(options) if explicit_prec else {**options, 'profile': 'precision'}
            for k in ('profile', 'position_tolerance_m', 'orientation_tolerance_rad'):
                move.pop(k, None)
            move.update(grasp_opts)
            target = move['targets'][0]
            if 'gripper_opening_m' in target and arm in gaps:
                target['gripper_opening_m'] = gaps[arm]
            retreat_move = {**move, 'targets': [{**target, 'pose': retreat}]}
            for k in ('profile', 'position_tolerance_m', 'orientation_tolerance_rad'):
                retreat_move.pop(k, None)
            retreat_move.update(pre_opts)
            batch.append(retreat_move)
            stage_opts_by_pick.append({
                'pregrasp': _effective_move_options(episode, pre_opts)[0],
                'grasp': _effective_move_options(episode, grasp_opts)[0],
            })
            if not explicit_prec and first_default_grasp is None:
                first_default_grasp = deepcopy(stage_opts_by_pick[-1]['grasp'])
        result = tools.preview_candidates(batch)
        evaluated = result.pop('results')
        for j, ((arm, pick), move, report, retreat_rep) in enumerate(zip(
                picks, moves, evaluated[:len(picks)], evaluated[len(picks):], strict=True)):
            # A distant direct precision preview can exhaust its budget before
            # reaching the object. Keep the direct verdict separate from a
            # successful staged entry, which is valid only for the coupled plan.
            if (not explicit_prec and report.get('reason') == 'step_limit' and arm in pick[2]
                    and not report.get('post_release_lift_blocked') and not retreat_rep.get('post_release_lift_blocked')):
                if not retreat_rep.get('feasible') and retreat_rep.get('reason'):
                    report = dict(retreat_rep, failed_stage='pregrasp', grasp_pose_direct_feasible=False)
                elif (retreat_rep.get('feasible') and not retreat_rep.get('post_release_vertical_lift')
                      and hasattr(tools, 'preview_grasp_entry')):
                    try:
                        entry = tools.preview_grasp_entry(batch[len(picks) + j], move)
                    except EnvironmentRequestError as exc:
                        if exc.error.code != 'request_rejected' or exc.execution_uncertain:
                            raise
                    except RequestRejected:
                        pass
                    else:
                        evaluated[j] = dict(entry, entry_from_pregrasp=True)
            # An explicit pose can be kinematically reachable even when its closing span cannot fit.
            if arm not in pick[2]:
                report = dict(report, grasp_span_exceeds_opening=True)
            if not report.get('post_release_lift_blocked') and retreat_rep.get('post_release_lift_blocked'):
                report = deepcopy(report)
                report['grasp_pose_direct_feasible'] = bool(report.get('feasible'))
                report['feasible'] = False
                report['reason'] = retreat_rep.get('reason') or 'post_release_lift_blocked'
                for extra_key in ('failed_stage', 'post_release_lift_blocked', 'post_release_vertical_lift',
                                  'requested_target_direct_feasible', 'safe_retraction_alternatives'):
                    if extra_key in retreat_rep:
                        report[extra_key] = deepcopy(retreat_rep[extra_key])
                report['pregrasp_post_release_lift_blocked'] = True
            reports[arm].append((move, report))
        well_reconstructed = (
            _snapshot_standoff_m(episode, rows[request['uid']]) == .030
            if rows and request and request.get('uid') in rows else None
        )
        placed, fallback, place_eval = _coupled(
            episode, picks, evaluated, options, place_reason=place_reason,
            stage_opts_by_pick=stage_opts_by_pick, preferred_arm=(request or {}).get('arm'),
            target_well_reconstructed=well_reconstructed)
        any_place_evaluated = any_place_evaluated or place_eval
        verified.extend(placed)
        pickups.extend(fallback)
        # Only skip a lone reversed jaw when every arm and pickup already places successfully.
        if len(placed) == len(picks) and len(plans) == len(targets) + 1:
            break
    # Axisymmetric upright fallback: sample alternative +Z goal yaws if default yaw twist blocked placement.
    if any_place_evaluated and not verified and pickups and rows and request and request.get('uid') in rows:
        row = rows[request['uid']]
        size = np.array(row.get('size_m') if row.get('size_m') is not None else [0]*3, float)
        try:
            rotation = _rotation(row)
        except (ValueError, TypeError):
            rotation = np.eye(3)
        base_goal = _placement(request, rows, size, rotation, row=row)
        if (base_goal is not None and request.get('place_mode', 'on_top') != 'align'
                and (request.get('place_yaw_free') or _is_axisymmetric_upright(row, size, rotation))
                and abs(float((base_goal[1] @ rotation)[2, 2])) >= .92):
            best_pick = sorted(pickups, key=lambda e: -e[0])[0][1]
            p_arm = best_pick['arm']
            g_pose = best_pick['grasp_pose']
            g_axes = Rotation.from_euler('xyz', g_pose[3:]).as_matrix()
            g_off = np.subtract(g_pose[:3], row['xyz_m'])
            yaw_moves, yaw_places = [], []
            for yaw_off in (np.pi / 2, -np.pi / 2, np.pi / 4, -np.pi / 4):
                z_rot = Rotation.from_euler('z', yaw_off).as_matrix()
                delta = z_rot @ base_goal[1]
                end = base_goal[0] + delta @ g_off
                p_axes = delta @ g_axes
                pre = _site(end - .06 * np.array([0., 0., -1.]), p_axes)
                fin = _site(end, p_axes)
                yaw_places.append((pre, fin))
                yaw_moves.append(dict(targets=[dict(arm=p_arm, pose=pre)], **pre_opts))
                yaw_moves.append(dict(targets=[dict(arm=p_arm, pose=fin)], **place_opts))
            try:
                y_res = _preview_without_lift(tools, yaw_moves[:MAX_PREVIEW_CANDIDATES])['results']
            except EnvironmentRequestError as exc:
                if exc.error.code != 'request_rejected' or exc.execution_uncertain:
                    raise
                y_res = []
            except RequestRejected:
                y_res = []
            for (pre, fin), r_pre, r_fin in zip(yaw_places, y_res[::2], y_res[1::2]):
                if r_pre.get('feasible') and r_fin.get('feasible'):
                    upgraded_plan = deepcopy(best_pick)
                    upgraded_plan.pop('next_step', None)
                    upgraded_plan.pop('place_rejection_reason', None)
                    lift_z = max(float(upgraded_plan['lift_pose'][2]), float(pre[2]))
                    upgraded_plan['lift_pose'] = [g_pose[0], g_pose[1], round(lift_z, 5), *g_pose[3:]]
                    upgraded_plan.update(preplace_pose=pre, place_pose=fin, post_release_pose=list(pre), place_verified=True)
                    if 'stage_move_options' in upgraded_plan:
                        upgraded_plan['stage_move_options']['preplace'] = _effective_move_options(episode, pre_opts)[0]
                        upgraded_plan['stage_move_options']['place'] = _effective_move_options(episode, place_opts)[0]
                    m_score = min(r_pre.get('targets', {}).get(p_arm, {}).get('min_margin_rad') or 0,
                                  r_fin.get('targets', {}).get(p_arm, {}).get('min_margin_rad') or 0)
                    verified.append((m_score, upgraded_plan))
                    break
    ranked = sorted(verified or pickups, key=lambda entry: -entry[0])
    if any_place_evaluated and not verified and ranked:
        top = ranked[0][1]
        top['place_unreachable_by_pick_arm'] = True
        if request and 'place_pose' in request and abs(abs(float(request['place_pose'][4])) - np.pi / 2) < .08:
            top['place_pose_frame_warning'] = (
                "Input place_pose uses OBJECT frame [x,y,z,rx,ry,rz] (flat/upright = [x,y,z,0,0,yaw]), NOT TCP pitch=1.5708. "
                "Passing ry=±1.5708 tilts the object 90 deg onto its side; re-query with [x,y,z,0,0,yaw] unless flipping 90 deg intentionally."
            )
        if rows and request and (relay_info := _find_table_relay(episode, rows, request, top, options)):
            top.update(relay_info)
        top['relay_guidance'] = (
            "Picking arm could not reach the target placement directly; if the target lies in the opposite arm's "
            "workspace, do not lift blind—use stage1_relay_plan / suggested_relay_object_pose (or an unobstructed central "
            "tabletop relay pose [x≈0,y,z,0,0,yaw] in OBJECT frame) to place there and withdraw clear, locate on the "
            "post-release snapshot, then run coupled pick-place with the other arm to the final target."
        )
    result['coupled_plan'] = [entry[1] for entry in (ranked if verified else ranked[:1])]
    req_arm = (request or {}).get('arm')
    if req_arm is not None:
        result['requested_arm_coupled_plan'] = deepcopy(
            next((entry[1] for entry in ranked if entry[1].get('arm') == req_arm), None)
        )
    if not explicit_prec and first_default_grasp is not None:
        result['_default_grasp_move_options'] = first_default_grasp
    return result, (pair for arm in reports.values() for pair in arm), targets

def _current_rotation(row):
    q = np.asarray(row.get('quaternion_wxyz'), float)
    if q.shape == (4,) and np.isfinite(q).all() and np.linalg.norm(q) > 1e-9:
        return _rotation(row)

def _feature_goal(req, center, tcp, size, *, profile=None):
    def vector(key, data=req):
        value = np.asarray(data[key], float)
        if value.shape != (3,) or not np.isfinite(value).all():
            raise RequestRejected('Use finite world vectors.')
        return value
    def direction(key, data=req):
        return _approach_axes(vector(key, data))[:, 0]
    feature = vector('feature_world') if 'feature_world' in req else (vector('point_world', req['pivot']) if center is None else center)
    eff_center = feature if center is None else center
    detail = dict(contact_ready=False)
    if pivot := req.get('pivot'):
        point, axis = vector('point_world', pivot), direction('axis_world', pivot)
        angle = pivot['angle_rad']
        if not np.isfinite(angle) or angle == 0:
            raise RequestRejected('Use a finite signed nonzero pivot angle in radians.')
        def radius(p):
            return np.linalg.norm(np.cross(p-point, axis))
        # Precision turns keep a 1 mm chord-sagitta bound. Clear approach/standard
        # turns can use a 3.5 mm bound while safe-path retiming still limits motion.
        obj_reach = (radius(center) + np.linalg.norm(size)/2) if center is not None else 0.
        reach = max(radius(tcp[:3, 3]), radius(feature), obj_reach, .001)
        turn_profile = profile if profile is not None else req.get('profile', 'precision')
        sagitta = .0035 if turn_profile in ('approach', 'standard') else .001
        turn_cap = .50 if turn_profile in ('approach', 'standard') else .25
        limit = min(turn_cap, 2*np.arccos(np.clip(1 - sagitta / reach, -1., 1.)))
        step = float(np.clip(angle, -limit, limit))
        delta = Rotation.from_rotvec(step*axis).as_matrix()
        destination = point + delta @ (feature-point)
        detail.update(turn_rad=step, step_turn_deg=round(float(np.degrees(step)), 3), remaining_rad=angle-step)
    else:
        destination, delta = vector('target_world'), np.eye(3)
        if 'axis_world' in req:
            start, end = direction('axis_world'), direction('target_axis_world')
            cross, dot = np.cross(start, end), start @ end
            sine = np.linalg.norm(cross)
            if sine < 1e-8 and dot < 0:
                raise RequestRejected('Opposite axes need a signed pivot to resolve the turn.')
            if sine >= 1e-8:
                delta = Rotation.from_rotvec(cross * (np.arctan2(sine, dot)/sine)).as_matrix()
    detail['feature_goal_world'] = destination.tolist()
    return destination + delta @ (eff_center-feature), delta, detail

def _raise_rejected(msg: str, details: dict) -> None:
    err = RequestRejected(msg)
    err.details = details
    raise err


def _format_measured_drift(binding):
    raw = (binding or {}).get('measured_drift')
    if not isinstance(raw, dict):
        return None, None
    pos = raw.get('rel_pos_drift_m')
    rot = raw.get('rel_rot_drift_deg')
    clean = {}
    parts = []
    if isinstance(pos, (int, float)) and not isinstance(pos, bool) and np.isfinite(float(pos)):
        clean['rel_pos_drift_m'] = round(float(pos), 5)
        parts.append(f"{float(pos) * 1000.0:.1f} mm")
    if isinstance(rot, (int, float)) and not isinstance(rot, bool) and np.isfinite(float(rot)):
        clean['rel_rot_drift_deg'] = round(float(rot), 1)
        parts.append(f"{float(rot):.1f} deg")
    if not clean:
        return None, None
    return clean, " / ".join(parts) + " vs 8.0 mm / 12.0 deg limit"


def _arm_num(arm_state, key):
    val = arm_state.get(key) if isinstance(arm_state, dict) else getattr(arm_state, key, None)
    if isinstance(val, (int, float)) and not isinstance(val, bool) and np.isfinite(float(val)):
        return float(val)
    return None


def _is_gripper_open(arm_state) -> bool:
    if arm_state is None:
        return False
    cmd = _arm_num(arm_state, 'gripper_command')
    pos = _arm_num(arm_state, 'gripper')
    if cmd is not None and pos is not None:
        return cmd >= 0.60 and pos >= 0.92
    if cmd is not None:
        return cmd >= 0.75
    if pos is not None:
        return pos >= 0.95
    return False


def _wrist_matrix(arm_state):
    try:
        if isinstance(arm_state, dict) and isinstance(arm_state.get('control_pose'), dict):
            cp = arm_state['control_pose']
            if 'quaternion' in cp and 'position' in cp:
                out = wrist(arm_state)
                return out if np.isfinite(out).all() else None
            if 'position' in cp:
                out = np.eye(4)
                out[:3, 3] = np.asarray(cp['position'], float)
                if 'orientation_wxyz' in cp:
                    out[:3, :3] = Rotation.from_quat(cp['orientation_wxyz'], scalar_first=True).as_matrix()
                    return out if np.isfinite(out).all() else None
                if 'rpy_xyz_rad' in cp:
                    out[:3, :3] = Rotation.from_euler('xyz', cp['rpy_xyz_rad']).as_matrix()
                    return out if np.isfinite(out).all() else None
        cp = getattr(arm_state, 'control_pose', None)
        if cp is not None and hasattr(cp, 'position') and hasattr(cp, 'quaternion'):
            out = np.eye(4)
            out[:3, :3] = Rotation.from_quat(cp.quaternion, scalar_first=True).as_matrix()
            out[:3, 3] = np.asarray(cp.position, float)
            return out if np.isfinite(out).all() else None
    except (TypeError, ValueError, KeyError):
        return None
    return None


def _finite_vec3(val):
    try:
        arr = np.asarray(val, dtype=float)
    except (TypeError, ValueError):
        return None
    if arr.shape != (3,) or not np.isfinite(arr).all():
        return None
    return [float(x) for x in arr.tolist()]


def _extract_requested_target(req):
    if not isinstance(req, dict):
        return None
    if isinstance(req.get('pivot'), dict):
        piv = req['pivot']
        if 'point_world' in piv and 'axis_world' in piv and 'angle_rad' in piv:
            pt = _finite_vec3(piv['point_world'])
            ax = _finite_vec3(piv['axis_world'])
            ang_raw = piv['angle_rad']
            if (pt is None or ax is None or np.linalg.norm(ax) <= 1e-8
                    or isinstance(ang_raw, bool) or not isinstance(ang_raw, (int, float))
                    or not np.isfinite(float(ang_raw))):
                return None
            target = dict(mode='pivot', point_world=pt, axis_world=ax, angle_rad=float(ang_raw))
            if 'feature_world' in req:
                fw = _finite_vec3(req['feature_world'])
                if fw is None:
                    return None
                target['feature_world'] = fw
            return target
    if 'feature_world' in req and 'target_world' in req:
        fw = _finite_vec3(req['feature_world'])
        tw = _finite_vec3(req['target_world'])
        if fw is None or tw is None:
            return None
        target = dict(mode='feature_world', feature_world=fw, target_world=tw)
        if 'axis_world' in req and 'target_axis_world' in req:
            aw = _finite_vec3(req['axis_world'])
            taw = _finite_vec3(req['target_axis_world'])
            if aw is None or taw is None or np.linalg.norm(aw) <= 1e-8 or np.linalg.norm(taw) <= 1e-8:
                return None
            target['axis_world'] = aw
            target['target_axis_world'] = taw
        return target
    return None


def clear_held_target_contexts(ep, arms_to_clear=None) -> None:
    contexts = getattr(ep, '_held_target_contexts', None) if ep is not None else None
    if not isinstance(contexts, dict):
        return
    if not arms_to_clear:
        contexts.clear()
        return
    for arm in list(arms_to_clear):
        contexts.pop(arm, None)


def retire_translated_held_targets(ep, start_state, end_state) -> None:
    contexts = getattr(ep, '_held_target_contexts', None) if ep is not None else None
    if not isinstance(contexts, dict) or not contexts or start_state is None or end_state is None:
        return
    start_arms = getattr(start_state, 'arms', None) or (start_state.get('arms') if isinstance(start_state, dict) else {}) or {}
    end_arms = getattr(end_state, 'arms', None) or (end_state.get('arms') if isinstance(end_state, dict) else {}) or {}
    for arm in list(contexts):
        T0 = _wrist_matrix(start_arms.get(arm))
        T1 = _wrist_matrix(end_arms.get(arm))
        if T0 is None or T1 is None:
            continue
        trans_m = float(np.linalg.norm(T1[:3, 3] - T0[:3, 3]))
        rot_deg = float(np.degrees(np.linalg.norm(Rotation.from_matrix(T1[:3, :3] @ T0[:3, :3].T).as_rotvec())))
        if (trans_m >= 0.015 and rot_deg < 3.0) or trans_m >= 0.080:
            contexts.pop(arm, None)


def active_held_target_context(ep, arm, arm_state=None, rows=None):
    contexts = getattr(ep, '_held_target_contexts', None) if ep is not None else None
    if not isinstance(contexts, dict) or arm not in contexts:
        return None
    ctx = contexts.get(arm)
    if not isinstance(ctx, dict):
        contexts.pop(arm, None)
        return None
    if _is_gripper_open(arm_state):
        contexts.pop(arm, None)
        return None
    if isinstance(rows, dict) and rows:
        seen_merges = set()
        cur_uid = ctx.get('held_uid')
        while isinstance(cur_uid, str) and cur_uid in rows and rows[cur_uid].get('merged_into') and cur_uid not in seen_merges:
            seen_merges.add(cur_uid)
            cur_uid = rows[cur_uid]['merged_into']
        if cur_uid and cur_uid != ctx.get('held_uid'):
            ctx['held_uid'] = cur_uid
        row_cur = rows.get(cur_uid) if cur_uid else None
        if isinstance(row_cur, dict):
            bind_cur = row_cur.get('attachment') or {}
            if (bind_cur.get('release_requested')
                    or bind_cur.get('state') == 'released'
                    or row_cur.get('released_unseen')
                    or row_cur.get('held_by') not in (None, arm)
                    or (bind_cur.get('arm') not in (None, arm) and bind_cur.get('state') in ('confirmed', 'candidate', 'suspect'))):
                contexts.pop(arm, None)
                return None
        for ouid, other in rows.items():
            if not isinstance(other, dict) or other.get('merged_into'):
                continue
            uid_eff = other.get('uid') or ouid
            if cur_uid and uid_eff == cur_uid:
                continue
            obind = other.get('attachment') or {}
            if other.get('held_by') == arm and obind.get('state') == 'confirmed' and obind.get('arm') == arm:
                contexts.pop(arm, None)
                return None
    return ctx


def is_held_transform_ready(uid, rows, arms, sid) -> bool:
    if not isinstance(rows, dict) or not isinstance(arms, dict) or not uid:
        return False
    row = rows.get(uid, {})
    if not isinstance(row, dict) or not row:
        return False
    arm, binding = row.get('held_by'), row.get('attachment') or {}
    center, rotation = np.asarray(row.get('xyz_m'), float), _current_rotation(row)
    propagated = row.get('pose_source') in ('kinematic', 'fused')
    measured = arms.get(arm, {})
    if (arm not in arms or contact_conflict({**measured, **(measured.get('metadata') or {})}, binding)
            or binding.get('conflicts') or binding.get('slip_detected') or binding.get('state') != 'confirmed' or binding.get('arm') != arm
            or binding.get('release_requested') or binding.get('disputed') or row.get('merged_into')
            or row.get('identity_state') in ('unresolved', 'ambiguous', 'disputed')
            or not row.get('pose_valid', True) or rotation is None or center.shape != (3,) or not np.isfinite(center).all()
            or (not propagated and (not usable(row) or row.get('measurement_snapshot', sid) != sid))
            or any(other is not row and not other.get('merged_into') and (other.get('held_by') == arm or
                   (other.get('attachment') or {}).get('arm') == arm and other['attachment'].get('state') in ('confirmed', 'suspect', 'candidate'))
                   for other in rows.values())):
        return False
    return True


def _held_subject_tokens(text: str) -> set[str]:
    import re
    head = re.split(
        r'\b(?:in|inside|into|from|on|at|near|under|above|below|behind|beside|between|with|covering|directly|held|grasped|gripped|carried|by|of)\b',
        (text or '').casefold(),
        maxsplit=1,
    )[0]
    stop = {
        'a', 'an', 'the', 'new', 'old', 'same', 'other', 'another', 'current', 'previous',
        'red', 'yellow', 'blue', 'green', 'orange', 'purple', 'pink', 'white', 'black',
        'gray', 'grey', 'brown', 'dark', 'light', 'pale', 'bright', 'gold', 'golden',
        'silver', 'wooden', 'wood', 'plastic', 'metal', 'table', 'tabletop', 'counter',
        'object', 'item', 'piece', 'thing', 'outer', 'inner', 'wall', 'body', 'upright',
        'side', 'top', 'bottom',
    }
    out_tok = set()
    for tok in re.findall(r'[a-z0-9]+', head):
        if tok in stop:
            continue
        if len(tok) > 3 and tok.endswith('s') and not tok.endswith('ss'):
            tok = tok[:-1]
        out_tok.add(tok)
    return out_tok


def _held_color_tokens(text: str) -> set[str]:
    import re
    head = re.split(
        r'\b(?:in|inside|into|from|on|at|near|under|above|below|behind|beside|between|with|covering|directly|held|grasped|gripped|carried|by|of)\b',
        (text or '').casefold(),
        maxsplit=1,
    )[0]
    norm = {'grey': 'gray', 'golden': 'gold'}
    colors = {
        'red', 'yellow', 'blue', 'green', 'orange', 'purple', 'pink', 'white', 'black',
        'gray', 'grey', 'brown', 'gold', 'golden', 'silver',
    }
    return {norm.get(t, t) for t in re.findall(r'[a-z0-9]+', head) if t in colors}


def evaluate_locate_held_identity(
    ep, f, out, *, rows, expected_uid=None, prompt=None, requested_camera=None,
    snapshot_id=None, historical=False, pre_existing_uids=None,
):
    import re
    from .validation import object_kind
    cur_rows = rows if isinstance(rows, dict) else {}
    known_prior = set(pre_existing_uids) if pre_existing_uids is not None else set()
    arms_pub = ((f or {}).get('public') or {}).get('arms') or (f or {}).get('arms') or {}
    has_explicit_expected = isinstance(expected_uid, str) and bool(expected_uid.strip())
    if historical and not has_explicit_expected:
        return None
    active_ctxs = {}
    if not historical and ep is not None and isinstance(getattr(ep, '_held_target_contexts', None), dict):
        for arm_k in list(ep._held_target_contexts):
            c = active_held_target_context(ep, arm_k, arms_pub.get(arm_k), cur_rows)
            if c and c.get('held_uid'):
                active_ctxs[arm_k] = c

    ctx = None
    exp_uid = None
    hold_arm = None
    if has_explicit_expected:
        raw_exp = expected_uid.strip()
        exp_uid = raw_exp
        seen_m = set()
        while exp_uid in cur_rows and cur_rows[exp_uid].get('merged_into') and exp_uid not in seen_m:
            seen_m.add(exp_uid)
            exp_uid = cur_rows[exp_uid]['merged_into']
        ctx = next((c for c in active_ctxs.values() if c.get('held_uid') in (raw_exp, exp_uid)), None) if not historical else None
        exp_row = cur_rows.get(exp_uid) or {}
        live_arm = exp_row.get('held_by') or (
            (exp_row.get('attachment') or {}).get('arm')
            if (exp_row.get('attachment') or {}).get('state') in ('confirmed', 'candidate', 'suspect')
            else None
        )
        hold_arm = live_arm or (ctx or {}).get('arm') or (exp_row.get('attachment') or {}).get('arm')
    else:
        if not active_ctxs:
            return None
        ordered_ctxs = sorted(
            active_ctxs.values(),
            key=lambda c: requested_camera != f"{c.get('arm')}_wrist",
        )
        for cand_ctx in ordered_ctxs:
            u = cand_ctx['held_uid']
            arm_c = cand_ctx['arm']
            lbl = (cur_rows.get(u) or {}).get('label') or cand_ctx.get('label') or ''
            is_wrist_cam = requested_camera == f"{arm_c}_wrist"
            if out.get('found') and out.get('uid') == u:
                ctx = cand_ctx
                break
            ret_u = out.get('uid') if out.get('found') else None
            ret_r = cur_rows.get(ret_u) if ret_u and ret_u != u else None
            ret_lbl = (ret_r.get('label') or '') if isinstance(ret_r, dict) else ''
            mk, mt, mc = object_kind(lbl), _held_subject_tokens(lbl), _held_color_tokens(lbl)
            if prompt:
                p_cf = prompt.casefold().strip()
                if p_cf == u.casefold():
                    ctx = cand_ctx
                    break
                external_spatial_rel = bool(
                    re.search(
                        r'\b(?:below|under|beneath|near|beside|next\s+to|behind|above|around|outside|away\s+from)\s+(?:the\s+)?(?:(?:left|right)\s+)?(?:gripper|fingers?|jaws?|hand)\b'
                        r'|\b(?:on|at|resting\s+on|sitting\s+on)\s+(?:the\s+)?(?:wooden\s+)?(?:table|tabletop|counter|surface|desk)\b',
                        p_cf,
                    )
                )
                has_grip_kw = (
                    not external_spatial_rel
                    and bool(
                        re.search(
                            r'\b(?:held|grasped|gripped|carried|holding|in[- ]hand)\b|\b(?:in|inside|within|between|by)\s+(?:the\s+)?(?:(?:left|right)\s+)?(?:gripper|fingers?|jaws?|hand)\b',
                            p_cf,
                        )
                    )
                )
                if external_spatial_rel and not has_grip_kw:
                    continue
                arm_ok = (len(active_ctxs) == 1) or (arm_c in p_cf) or is_wrist_cam
                pk, pt, pc = object_kind(prompt), _held_subject_tokens(prompt), _held_color_tokens(prompt)
                noun_disjoint = bool(pt and mt and not (pt & mt))
                kind_conflict = bool((pk and mk and pk != mk and not (pt & mt)) or noun_disjoint)
                color_conflict = bool(pc and mc and not (pc & mc))
                if pt and mt:
                    label_overlap = bool(pt & mt)
                else:
                    label_overlap = bool(pk and mk and pk == mk)
                if kind_conflict or color_conflict:
                    continue
                if not has_grip_kw and isinstance(ret_r, dict) and not ret_r.get('held_by') and (ret_r.get('attachment') or {}).get('arm') != arm_c:
                    rk, rt, rc = object_kind(ret_lbl), _held_subject_tokens(ret_lbl), _held_color_tokens(ret_lbl)
                    if ret_u in known_prior or (rt and mt and not (rt & mt)) or (rk and mk and rk != mk) or (rc and mc and not (rc & mc)):
                        continue
                if arm_ok and (has_grip_kw or label_overlap):
                    ctx = cand_ctx
                    break
            elif is_wrist_cam:
                if isinstance(ret_r, dict) and not ret_r.get('held_by') and (ret_r.get('attachment') or {}).get('arm') != arm_c:
                    rk, rt, rc = object_kind(ret_lbl), _held_subject_tokens(ret_lbl), _held_color_tokens(ret_lbl)
                    if ret_u in known_prior or (rt and mt and not (rt & mt)) or (rk and mk and rk != mk) or (rc and mc and not (rc & mc)):
                        continue
                ctx = cand_ctx
                break
        if ctx is None:
            return None
        exp_uid = ctx['held_uid']
        hold_arm = ctx['arm']

    exp_row = cur_rows.get(exp_uid) or {}
    exp_label = exp_row.get('label') or (ctx or {}).get('label')
    cand_found = bool(out.get('found'))
    ret_uid = out.get('uid') if cand_found else None
    matched_uid = bool(cand_found and ret_uid == exp_uid)
    inferred_unseen = bool(
        out.get('stationary_occluded')
        or (out.get('_locate_meta') or {}).get('inferred')
        or out.get('quality') == 'inferred'
    )
    pose_restored = bool(
        matched_uid
        and not inferred_unseen
        and not historical
        and is_held_transform_ready(exp_uid, cur_rows, arms_pub, snapshot_id)
    )
    rej = out.get('rejection') if isinstance(out.get('rejection'), dict) else {}
    conflicts = [u for u in (rej.get('conflicting_uids') or ()) if isinstance(u, str)]
    conflict_labels = {
        u: (cur_rows.get(u) or {}).get('label')
        for u in conflicts
        if isinstance(cur_rows.get(u), dict) and (cur_rows.get(u) or {}).get('label')
    }
    prior_mismatches = list((ctx or {}).get('recent_mismatch_uids') or ())
    if ctx is not None:
        exp_bind_loc = (exp_row.get('attachment') or {}) if isinstance(exp_row, dict) else {}
        arm_st_loc = arms_pub.get(hold_arm) if hold_arm in arms_pub else None
        open_models_loc = getattr(getattr(ep, 'reach_tools', None), 'opening_models', None) or {}
        arm_model_loc = (
            open_models_loc.get(hold_arm)
            if isinstance(open_models_loc, dict) and isinstance(open_models_loc.get(hold_arm), dict)
            else {}
        )
        cc_loc = (
            contact_conflict({**arm_model_loc, **arm_st_loc, **(arm_st_loc.get('metadata') or {})}, exp_bind_loc)
            if isinstance(arm_st_loc, dict)
            else exp_bind_loc.get('contact_conflict')
        )
        if not historical and (
            exp_bind_loc.get('slip_detected')
            or exp_bind_loc.get('release_requested')
            or exp_bind_loc.get('state') == 'released'
            or cc_loc in ('closed_empty', 'open_without_pressure', 'wedged_zero_travel')
        ):
            ctx['grip_unreliable'] = True
            ctx['pre_slip_offset_invalid'] = True
        if pose_restored:
            att_start_changed = (
                ctx.get('origin_attachment_start_snapshot') != (exp_row.get('attachment') or {}).get('start_snapshot')
            )
            if (
                ctx.get('grip_unreliable')
                or ctx.get('pre_slip_offset_invalid')
                or att_start_changed
                or snapshot_id != ctx.get('origin_snapshot_id')
            ):
                ctx['requested_target'] = None
                ctx['pre_slip_offset_invalid'] = False
                ctx['grip_confirmed'] = False
            else:
                ctx['grip_confirmed'] = True
            ctx['grip_unreliable'] = False
            ctx['reasons'] = []
        else:
            if cand_found and isinstance(ret_uid, str) and ret_uid != exp_uid:
                m_list = ctx.setdefault('recent_mismatch_uids', [])
                if ret_uid not in m_list:
                    m_list.append(ret_uid)
            if conflicts:
                c_list = ctx.setdefault('recent_conflict_uids', [])
                for cu in conflicts:
                    if cu not in c_list:
                        c_list.append(cu)

    arm_desc = f"{hold_arm} gripper" if hold_arm else "Holding gripper"
    lbl_desc = f" ({exp_label!r})" if exp_label else ""
    uid_free_alt = (
        f", or proceed directly with UID-free twin_query(snapshot_id={snapshot_id!r}, kinematics={{'transform': {{'arm': {hold_arm!r}, ...}}}})"
        if hold_arm in arms_pub else ""
    )
    if not cand_found:
        status = 'localization_failed'
        if conflicts or prior_mismatches:
            conf_txt = ", ".join(
                f"{u} ({conflict_labels[u]!r})" if u in conflict_labels else u
                for u in conflicts
            ) if conflicts else "none"
            prior_txt = f" earlier locate returned unmerged candidate(s) {prior_mismatches};" if prior_mismatches else ""
            sep_targets = ", ".join(conflicts) if conflicts else "neighboring objects"
            guidance = (
                f"Tool ran, but localization failed (found=false) and {arm_desc} still records held_uid={exp_uid!r}{lbl_desc} "
                f"(held pose NOT restored):{prior_txt} current view conflicted with {conf_txt}. "
                f"From a view clearly separating {exp_uid} from {sep_targets}, pick an interior pixel on {exp_uid} with prompt={exp_uid!r}{uid_free_alt}."
            )
        else:
            guidance = (
                f"Tool ran, but localization failed (found=false: {out.get('reason')}); held {exp_uid!r}{lbl_desc} on {arm_desc} "
                f"is NOT restored. Select an interior pixel on {exp_uid} across unobstructed calibrated views with prompt={exp_uid!r}{uid_free_alt}."
            )
    elif not matched_uid:
        status = 'uid_mismatch'
        guidance = (
            f"{arm_desc} still records held_uid={exp_uid!r}{lbl_desc}, whereas locate returned new candidate {ret_uid!r} "
            f"(quality={out.get('quality')!r}, pose_valid={out.get('pose_valid')}) without updating or restoring {exp_uid!r}. "
            f"Do NOT merge blindly or use {ret_uid!r}'s coordinates as {exp_uid!r}'s held pose; pass prompt={exp_uid!r} with an interior pixel on {exp_uid}{uid_free_alt}."
        )
    elif not pose_restored:
        status = 'matched_uid_pose_unrestored'
        guidance = (
            f"Locate matched {exp_uid!r}{lbl_desc} on {arm_desc}, but its rigid held pose / grip confirmation remains unrestored "
            f"for held_uid transform (quality={out.get('quality')!r}, pose_valid={out.get('pose_valid')}). "
            f"Move slightly into clear two-view visibility if re-fitting{uid_free_alt}."
        )
    else:
        status = 'restored'
        guidance = (
            f"Held {exp_uid!r}{lbl_desc} on {arm_desc} is confirmed and rigid-pose valid on snapshot_id={snapshot_id!r}; "
            f"you may resume kinematics.transform(held_uid={exp_uid!r}, ...)."
        )

    result = dict(
        expected_uid=exp_uid,
        expected_label=exp_label,
        holding_arm=hold_arm,
        tool_succeeded=True,
        candidate_found=cand_found,
        returned_uid=ret_uid,
        matched_expected_uid=matched_uid,
        held_pose_restored=pose_restored,
        status=status,
        guidance=guidance,
    )
    if conflicts:
        result['conflicting_uids'] = conflicts
        if conflict_labels:
            result['conflicting_labels'] = conflict_labels
    if prior_mismatches:
        result['prior_unmerged_candidate_uids'] = prior_mismatches
    return result


def attach_held_target_check(ep, manifest, poses_by_arm, verdicts_by_arm, best_index_by_arm=None):
    if ep is None or not isinstance(manifest, dict):
        return None
    arms_state = (manifest.get('state') or {}).get('arms') or {}
    rows = dict(getattr(getattr(ep, 'twin', None), 'rows', None) or {})
    sid = manifest.get('snapshot_id')
    checks = {}
    for arm, cand_poses in poses_by_arm.items():
        if not cand_poses:
            continue
        arm_st = arms_state.get(arm)
        ctx = active_held_target_context(ep, arm, arm_st, rows)
        if not ctx or not isinstance(ctx.get('requested_target'), dict):
            continue
        req_tgt = ctx['requested_target']
        if req_tgt.get('mode') == 'pivot':
            p_ref0 = np.asarray(req_tgt['point_world'], float)
            p_goal = p_ref0.copy()
        elif req_tgt.get('mode') == 'feature_world':
            p_ref0 = np.asarray(req_tgt['feature_world'], float)
            p_goal = np.asarray(req_tgt['target_world'], float)
        else:
            continue
        if p_ref0.shape != (3,) or p_goal.shape != (3,) or not (np.isfinite(p_ref0).all() and np.isfinite(p_goal).all()):
            continue
        held_uid = ctx.get('held_uid')
        row_now = rows.get(held_uid) if held_uid and isinstance(rows, dict) else None
        bind_now = (row_now.get('attachment') or {}) if isinstance(row_now, dict) else {}
        open_models = getattr(getattr(ep, 'reach_tools', None), 'opening_models', None) or {}
        arm_model = open_models.get(arm) if isinstance(open_models, dict) and isinstance(open_models.get(arm), dict) else {}
        cc_now = (
            contact_conflict({**arm_model, **arm_st, **(arm_st.get('metadata') or {})}, bind_now)
            if isinstance(arm_st, dict) else bind_now.get('contact_conflict')
        )
        unreliable = bool(
            ctx.get('grip_unreliable')
            or cc_now in ('closed_empty', 'open_without_pressure', 'wedged_zero_travel')
            or bind_now.get('slip_detected')
            or bind_now.get('release_requested')
            or bind_now.get('state') == 'released'
        )
        base_entry = dict(
            held_uid=held_uid,
            label=ctx.get('label'),
            origin_snapshot_id=ctx.get('origin_snapshot_id'),
            target_mode=req_tgt['mode'],
            reference_point_world=p_ref0.tolist(),
            goal_point_world=p_goal.tolist(),
        )
        if unreliable:
            ctx['grip_unreliable'] = True
            ctx['pre_slip_offset_invalid'] = True
            checks[arm] = dict(
                **base_entry,
                reliable=False,
                status='grip_unverified',
                guidance=(
                    f"Grip retention for {held_uid or 'held object'} on {arm} gripper is unverified/conflicted; "
                    f"cannot reliably predict held feature motion from prior coordinates. Inspect {arm}_wrist and head RGB first."
                ),
            )
            continue
        R0 = np.asarray(ctx['origin_tcp_rot'], float)
        t0 = np.asarray(ctx['origin_tcp_pos'], float)
        if R0.shape != (3, 3) or t0.shape != (3,) or not (np.isfinite(R0).all() and np.isfinite(t0).all()):
            continue
        p_local = R0.T @ (p_ref0 - t0)
        cur_T = _wrist_matrix(arm_st)
        R_cur = cur_T[:3, :3] if cur_T is not None else R0
        t_cur = cur_T[:3, 3] if cur_T is not None else t0
        verdicts = verdicts_by_arm.get(arm) or []
        cand_checks = []
        for idx, pose in enumerate(cand_poses, 1):
            try:
                pose_arr = np.asarray(pose, dtype=float)
            except (TypeError, ValueError):
                continue
            if pose_arr.shape != (6,) or not np.isfinite(pose_arr).all():
                continue
            t_k = pose_arr[:3]
            R_k = Rotation.from_euler('xyz', pose_arr[3:6]).as_matrix()
            p_pred = R_k @ p_local + t_k
            drift_vec = p_pred - p_goal
            drift_m = float(np.linalg.norm(drift_vec))
            rot_deg = float(np.degrees(np.linalg.norm(Rotation.from_matrix(R_k @ R_cur.T).as_rotvec())))
            trans_mm = float(np.linalg.norm(t_k - t_cur) * 1000.0)
            if not (np.isfinite(p_pred).all() and np.isfinite(drift_m) and np.isfinite(rot_deg) and np.isfinite(trans_mm)):
                continue
            drift_mm = round(drift_m * 1000.0, 1)
            if drift_m <= 0.012:
                c_status = 'aligned'
            elif rot_deg < 3.0 and trans_mm > 5.0:
                c_status = 'translation_or_reaim'
            else:
                c_status = 'pivot_drift_warning'
            v_k = verdicts[idx - 1] if idx - 1 < len(verdicts) and isinstance(verdicts[idx - 1], dict) else {}
            cand_checks.append(dict(
                input_index=idx,
                reachable=bool(v_k.get('reachable')),
                predicted_point_world=p_pred.tolist(),
                drift_xyz_m=drift_vec.tolist(),
                drift_m=drift_m,
                drift_mm=drift_mm,
                wrist_rotation_deg=round(rot_deg, 1),
                status=c_status,
            ))
        if not cand_checks:
            continue
        best_idx = (best_index_by_arm or {}).get(arm) if isinstance(best_index_by_arm, dict) else None
        primary = next((c for c in cand_checks if c['input_index'] == best_idx), None) if best_idx is not None else None
        if primary is None:
            primary = next((c for c in cand_checks if c['reachable']), cand_checks[0])
        if req_tgt['mode'] == 'pivot':
            uid_free_hint = (
                f"twin_query(snapshot_id={sid!r}, kinematics={{'transform': {{'arm': {arm!r}, "
                f"'pivot': {{'point_world': {[round(v, 4) for v in p_goal.tolist()]}, "
                f"'axis_world': {[round(v, 4) for v in req_tgt['axis_world']]}, 'angle_rad': {round(req_tgt['angle_rad'], 4)}}}}}}})"
            )
        else:
            uid_free_hint = (
                f"twin_query(snapshot_id={sid!r}, kinematics={{'transform': {{'arm': {arm!r}, "
                f"'feature_world': {[round(v, 4) for v in p_ref0.tolist()]}, "
                f"'target_world': {[round(v, 4) for v in p_goal.tolist()]}}}}})"
            )
        if primary['status'] == 'pivot_drift_warning':
            guidance = (
                f"Assuming no slip since snapshot {ctx.get('origin_snapshot_id')!r}, candidate {primary['input_index']} rotates {arm} wrist "
                f"by {primary['wrist_rotation_deg']} deg and shifts planned target {[round(v, 4) for v in p_goal.tolist()]} by {primary['drift_mm']} mm "
                f"(to {[round(v, 4) for v in primary['predicted_point_world']]}). If keeping {[round(v, 4) for v in p_goal.tolist()]} aligned was intended, "
                f"use UID-free {uid_free_hint} instead; execute this wrist pose only if intentionally moving to a new target."
            )
        elif primary['status'] == 'translation_or_reaim':
            guidance = (
                f"Candidate {primary['input_index']} mainly translates {arm} wrist ({primary['drift_mm']} mm from prior point "
                f"{[round(v, 4) for v in p_goal.tolist()]} with {primary['wrist_rotation_deg']} deg rotation). Proceed if intentionally re-aiming, "
                f"then use the updated working feature 3D point for subsequent pivot turns."
            )
        else:
            guidance = (
                f"Assuming no slip since snapshot {ctx.get('origin_snapshot_id')!r}, candidate {primary['input_index']} keeps planned target "
                f"{[round(v, 4) for v in p_goal.tolist()]} within {primary['drift_mm']} mm."
            )
        twin_obj = getattr(ep, 'twin', None)
        twin_synced_here = (sid is not None and getattr(twin_obj, 'snapshot_id', None) == sid)
        has_competing = (
            any(
                other is not row_now and isinstance(other, dict) and not other.get('merged_into')
                and (
                    other.get('held_by') == arm
                    or ((other.get('attachment') or {}).get('arm') == arm
                        and (other.get('attachment') or {}).get('state') in ('confirmed', 'suspect', 'candidate'))
                )
                for other in rows.values()
            )
            if isinstance(row_now, dict) and isinstance(rows, dict) else False
        )
        live_confirmed = bool(
            twin_synced_here
            and isinstance(row_now, dict)
            and not row_now.get('merged_into')
            and row_now.get('identity_state') not in ('unresolved', 'ambiguous', 'disputed')
            and row_now.get('held_by') == arm
            and bind_now.get('state') == 'confirmed'
            and bind_now.get('arm') == arm
            and bind_now.get('start_snapshot') == ctx.get('origin_attachment_start_snapshot')
            and not bind_now.get('disputed')
            and not bind_now.get('conflicts')
            and not bind_now.get('slip_detected')
            and not bind_now.get('release_requested')
            and not has_competing
            and not cc_now
            and not ctx.get('pre_slip_offset_invalid')
        )
        checks[arm] = dict(
            **base_entry,
            reliable=bool(ctx.get('grip_confirmed')) and live_confirmed,
            assumption='rigid_in_hand_no_slip_since_origin_snapshot',
            status=primary['status'],
            selected_input_index=primary['input_index'],
            selected_drift_mm=primary['drift_mm'],
            candidates=cand_checks,
            guidance=guidance,
        )
    return checks or None


def _reject_held_transform(uid, row, req, rows, arms, sid, *, propagated, center, rotation, ep=None, state_version=None):
    arm = row.get('held_by')
    binding = row.get('attachment') or {}
    att_arm = binding.get('arm')
    arm_eff = arm if arm in arms else (att_arm if att_arm in arms else (arm or att_arm))
    if arm_eff not in arms:
        def _closed_val(v, thresh):
            return isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(float(v)) and float(v) < thresh
        closed_arms = [
            aname for aname, astate in arms.items()
            if isinstance(astate, dict) and (
                _closed_val(astate.get('gripper_command'), 0.5)
                or _closed_val(astate.get('gripper'), 0.90)
            )
        ]
        if len(closed_arms) == 1:
            arm_eff = closed_arms[0]
    wcam = f"{arm_eff}_wrist" if arm_eff else "wrist"
    arm_txt = f"{arm_eff} gripper" if arm_eff else "gripper"
    label = row.get('label')
    label_txt = f" ({label!r})" if label else ""
    measured = arms.get(arm, {}) if arm in arms else (arms.get(arm_eff, {}) if arm_eff in arms else {})

    reasons = []
    competing = []
    if not row:
        reasons.append('unknown_uid')
    else:
        if row.get('merged_into'):
            reasons.append(f"merged_into:{row['merged_into']}")
        att_state = binding.get('state')
        if arm not in arms:
            reasons.append(f"attachment_{att_state}" if att_state else 'not_bound_to_holding_arm')
        else:
            if att_state != 'confirmed':
                reasons.append(f"attachment_{att_state or 'unconfirmed'}")
            if att_arm != arm:
                reasons.append('attachment_arm_mismatch')
        cc = contact_conflict({**measured, **(measured.get('metadata') or {})}, binding) if arm in arms else binding.get('contact_conflict')
        if cc:
            reasons.append(f"contact_conflict:{cc}")
        elif binding.get('contact_conflict'):
            reasons.append(f"contact_conflict:{binding['contact_conflict']}")
        if binding.get('slip_detected'):
            reasons.append('slip_detected')
        if binding.get('release_requested'):
            reasons.append('release_requested')
        if binding.get('disputed'):
            reasons.append('binding_disputed')
        if binding.get('conflicts'):
            reasons.append('contact_conflict_frames')
        if arm_eff in arms:
            for ouid, other in rows.items():
                if other is row or other.get('merged_into'):
                    continue
                oatt = other.get('attachment') or {}
                if other.get('held_by') == arm_eff or (oatt.get('arm') == arm_eff and oatt.get('state') in ('confirmed', 'suspect', 'candidate')):
                    competing.append(other.get('uid') or ouid)
            if competing:
                reasons.append('competing_arm_binding')
        if row.get('identity_state') in ('unresolved', 'ambiguous', 'disputed'):
            reasons.append(f"identity_{row['identity_state']}")
        pose_rej = [str(r) for r in (row.get('pose_rejection') or ()) if r]
        if not row.get('pose_valid', True):
            if pose_rej:
                reasons.extend(f"pose_rejected:{r}" for r in pose_rej)
            else:
                reasons.append('pose_invalid')
        if rotation is None or center.shape != (3,) or not np.isfinite(center).all():
            reasons.append('missing_or_invalid_6d_pose')
        if not propagated and not usable(row):
            reasons.append(f"unpropagated_pose_unusable:{row.get('quality', 'unknown')}")
        if not propagated and row.get('measurement_snapshot', sid) != sid:
            reasons.append('stale_measurement_snapshot')
    reasons = list(dict.fromkeys(reasons)) or ['unverified_held_pose']

    drift_dict, drift_txt = _format_measured_drift(binding)
    pose_rej = [str(r) for r in (row.get('pose_rejection') or ()) if r]
    vis_cams = list(row.get('visible_cameras') or ())
    sid_txt = repr(sid) if sid else "current snapshot_id"
    reason_set = set(reasons)

    comp_note = (
        f" Also note competing binding on {arm_eff}: {competing} (exclude supports, neighbors and loose contents)."
        if competing else ""
    )
    att_unconfirmed = (arm not in arms) or (binding.get('state') != 'confirmed') or (binding.get('arm') != arm)
    id_unconfirmed = any(r.startswith('identity_') for r in reasons)
    if arm_eff in arms and 'pivot' in req:
        uid_free_call = (
            f"twin_query(snapshot_id={sid_txt}, kinematics={{'transform': {{'arm': {arm_eff!r}, "
            f"'pivot': {{'point_world': [...], 'axis_world': [...], 'angle_rad': ...}}}}}})"
        )
    elif arm_eff in arms and 'feature_world' in req:
        uid_free_call = (
            f"twin_query(snapshot_id={sid_txt}, kinematics={{'transform': {{'arm': {arm_eff!r}, "
            f"'feature_world': [...], 'target_world': [...]}}}})"
        )
    elif arm_eff in arms:
        uid_free_call = (
            f"twin_query(snapshot_id={sid_txt}, kinematics={{'transform': {{'arm': {arm_eff!r}, "
            f"'feature_world': [...], 'target_world': [...]}}}}) or direct TCP transform(xyz_m, approach, jaw_axis)"
        )
    else:
        uid_free_call = "direct TCP transform(xyz_m, approach, jaw_axis)"

    if 'unknown_uid' in reason_set or any(r.startswith('merged_into:') for r in reasons):
        target_u = row.get('merged_into')
        next_step = (
            f"Use merged target held_uid={target_u!r} on snapshot_id={sid_txt}."
            if target_u else
            f"Localize the held object on snapshot_id={sid_txt} with locate(method='segment', ...) to obtain a valid UID, or use UID-free {uid_free_call}."
        )
    elif ({'contact_conflict:closed_empty', 'contact_conflict:open_without_pressure', 'slip_detected', 'attachment_released', 'release_requested'} & reason_set):
        next_step = (
            f"Inspect {wcam} and head RGB on snapshot_id={sid_txt} first (do NOT abort blindly—thin parts <=2 mm can report closed_empty while still pinched): "
            f"if {uid}{label_txt} slipped out, re-localize and re-grasp it; if visibly still held in {arm_txt}, measure the current working feature/point via locate(method='triangulate', ...) or twin_query(coordinates=...) and call UID-free {uid_free_call} (never pass a new descriptive prompt to locate on {uid})."
        )
    elif att_unconfirmed or id_unconfirmed:
        comp_txt = f" (competing on {arm_eff}: {competing})" if competing else ""
        drift_clause = f" and measured drift is {drift_txt}" if drift_txt else ""
        pose_clause = f" (pose_rejection={pose_rej})" if pose_rej else ""
        next_step = (
            f"Grip binding or identity for {uid}{label_txt} on {arm_txt} is not uniquely confirmed{comp_txt}{drift_clause}{pose_clause} "
            f"(0-step locate on the same snapshot cannot promote held_by, and passing a new descriptive prompt creates duplicate table UIDs). "
            f"Check {wcam} and head RGB on snapshot_id={sid_txt}: if {uid} is securely held, verify the current working feature/point 3D coordinates (locate(method='triangulate', ...) or twin_query(coordinates=...)) "
            f"and call UID-free {uid_free_call} directly without exec_command Euler scripts."
        )
    elif ('contact_conflict:relative_pose_drift' in reason_set or 'pose_rejected:attachment_correction_limit' in reason_set) and drift_txt:
        next_step = (
            f"Held {uid}{label_txt} shifted relative to {arm_txt} grip anchor ({drift_txt}); 0-step locate cannot clear >=8 mm / 12 deg grip-anchor drift "
            f"(and passing a new descriptive prompt to locate spawns duplicate table UIDs). Reuse snapshot_id={sid_txt}: inspect {wcam} and head crops to verify {uid}'s actual position/angle between the fingers, "
            f"measure the current working feature/point 3D coordinates (locate(method='triangulate', ...) or twin_query(coordinates=...)), and call UID-free {uid_free_call} directly without exec_command Euler scripts."
            + comp_note
        )
    elif 'pose_rejected:occluded_pose_underconstrained' in reason_set or (arm in arms and not row.get('pose_valid', True) and not vis_cams):
        next_step = (
            f"Held {uid}{label_txt} in {arm_txt} is occluded/underconstrained (visible_cameras={vis_cams}) on snapshot_id={sid_txt}. "
            f"Inspect any visible contour in {wcam}/head on snapshot_id={sid_txt} to measure the working feature/point and call UID-free {uid_free_call}, "
            f"or rotate/translate {arm_txt} slightly into clear view for capture_scene + locate(method='segment', prompt={uid!r}, camera=..., point=[row,col]) (always pass prompt={uid!r}, never a new descriptive prompt)."
            + comp_note
        )
    elif any(r.startswith('pose_rejected:') for r in reasons):
        next_step = (
            f"Held {uid}{label_txt} is bound to {arm_txt}, but its 3D silhouette/pose fit was rejected ({', '.join(pose_rej)}). "
            f"Reuse snapshot_id={sid_txt}: inspect {wcam} and head crops to check {uid}'s shaft/body axis and tip offset relative to {arm_txt} fingers, "
            f"then call UID-free {uid_free_call} directly (or if border-clipped, move slightly into full view and call locate(method='segment', prompt={uid!r}, camera=..., point=[row,col])—never a new descriptive prompt)."
            + comp_note
        )
    elif competing:
        next_step = (
            f"Multiple objects ({[uid, *competing]}) are bound or candidate-bound to {arm_txt}. "
            f"Check {wcam} and head RGB on snapshot_id={sid_txt} and call UID-free {uid_free_call} directly from measured working feature/point coordinates (never pass a new descriptive prompt to locate on {uid})."
        )
    else:
        next_step = (
            f"Re-verify {uid}{label_txt} in {wcam} and head on snapshot_id={sid_txt} and call UID-free {uid_free_call} "
            f"(if re-fitting {uid}, pass prompt={uid!r} rather than a new descriptive prompt)."
        )

    info = dict(
        subject='held_object',
        held_uid=uid,
        label=label,
        holding_arm=arm_eff,
        held_by=arm,
        attachment_state=binding.get('state'),
        snapshot_id=sid,
        visible_cameras=vis_cams,
        reasons=reasons,
        next_step=next_step,
    )
    if pose_rej:
        info['pose_rejection'] = pose_rej
    if drift_dict is not None:
        info['measured_drift'] = drift_dict
    if competing:
        info['competing_uids'] = competing
    req_tgt = _extract_requested_target(req)
    if req_tgt is not None:
        info['requested_target'] = req_tgt
        if arm_eff in arms:
            uid_free_tf = dict(arm=arm_eff)
            if req_tgt['mode'] == 'pivot':
                uid_free_tf['pivot'] = dict(
                    point_world=req_tgt['point_world'],
                    axis_world=req_tgt['axis_world'],
                    angle_rad=req_tgt['angle_rad'],
                )
                if 'feature_world' in req_tgt:
                    uid_free_tf['feature_world'] = req_tgt['feature_world']
            else:
                for k_tf in ('feature_world', 'target_world', 'axis_world', 'target_axis_world'):
                    if k_tf in req_tgt:
                        uid_free_tf[k_tf] = req_tgt[k_tf]
            info['uid_free_transform'] = uid_free_tf
    abandoned_target = any(k in req for k in ('place_pose', 'receiver_uid', 'delta_xyz_m', 'delta_rpy_rad'))
    if ep is not None and abandoned_target and isinstance(getattr(ep, '_held_target_contexts', None), dict):
        for arm_k, c_old in list(ep._held_target_contexts.items()):
            if isinstance(c_old, dict) and (c_old.get('held_uid') == uid or (arm_eff in arms and arm_k == arm_eff)):
                c_old['requested_target'] = None
    if ep is not None and arm_eff in arms and uid:
        tcp0 = _wrist_matrix(arms[arm_eff])
        if tcp0 is not None:
            grip_unrel = bool(
                {'contact_conflict:closed_empty', 'contact_conflict:open_without_pressure',
                 'slip_detected', 'attachment_released', 'release_requested'} & reason_set
            )
            contexts = ep.__dict__.setdefault('_held_target_contexts', {})
            prev_ctx = contexts.get(arm_eff) if isinstance(contexts.get(arm_eff), dict) else {}
            same_hold = prev_ctx.get('held_uid') == uid and prev_ctx.get('origin_snapshot_id') == sid
            next_req_tgt = (
                req_tgt
                if req_tgt is not None
                else (None if abandoned_target else (prev_ctx.get('requested_target') if same_hold else None))
            )
            contexts[arm_eff] = dict(
                held_uid=uid,
                label=label,
                arm=arm_eff,
                origin_snapshot_id=sid,
                origin_state_version=state_version,
                origin_attachment_start_snapshot=binding.get('start_snapshot'),
                origin_tcp_pos=tcp0[:3, 3].tolist(),
                origin_tcp_rot=tcp0[:3, :3].tolist(),
                requested_target=next_req_tgt,
                reasons=list(reasons),
                grip_unreliable=grip_unrel,
                pre_slip_offset_invalid=bool(grip_unrel or (prev_ctx.get('pre_slip_offset_invalid') if same_hold and req_tgt is None else False)),
                grip_confirmed=bool(arm == arm_eff and binding.get('state') == 'confirmed' and binding.get('arm') == arm_eff and not grip_unrel),
                recent_mismatch_uids=list(prev_ctx.get('recent_mismatch_uids', ())) if same_hold else [],
                recent_conflict_uids=list(prev_ctx.get('recent_conflict_uids', ())) if same_hold else [],
            )
    if 'receiver_uid' in req:
        info['receiver_uid'] = req['receiver_uid']
        info['scope_note'] = f"Rejection is on held object {uid}'s grip/pose, not receiver {req['receiver_uid']}."

    summary_bits = [f"held_uid={uid!r}{label_txt}", f"arm={arm_eff!r}", f"reasons={reasons}"]
    if drift_txt:
        summary_bits.append(f"measured_drift=({drift_txt})")
    if 'receiver_uid' in req:
        summary_bits.append(f"subject='held_object' (not receiver {req['receiver_uid']!r})")
    msg = (
        "Require one confirmed, resolved holding arm and a valid current rigid pose "
        f"[{'; '.join(summary_bits)}]. Next: {next_step}"
    )
    _raise_rejected(msg, {'transform_rejection': info})


def _reject_receiver_transform(base_msg, uid, req, rows, size, sid, *, placement_reason=None, ep=None):
    hrow_ctx = rows.get(uid, {}) if isinstance(rows, dict) else {}
    harm_ctx = hrow_ctx.get('held_by') or (hrow_ctx.get('attachment') or {}).get('arm')
    clear_held_target_contexts(ep, [harm_ctx] if harm_ctx else None)
    ruid = req.get('receiver_uid')
    rrow = rows.get(ruid, {}) if ruid else {}
    rlabel = rrow.get('label')
    rlabel_txt = f" ({rlabel!r})" if rlabel else ""
    reasons = []
    if ruid == uid:
        reasons.append('receiver_equals_held_uid')
    if size.shape != (3,) or not np.isfinite(size).all() or not np.all(size > 0):
        reasons.append('held_size_unmeasured')
    if not rrow:
        if ruid is not None:
            reasons.append('unknown_receiver_uid')
    else:
        if rrow.get('merged_into'):
            reasons.append(f"receiver_merged_into:{rrow['merged_into']}")
        if rrow.get('identity_state') == 'unresolved':
            reasons.append('receiver_identity_unresolved')
        if _current_rotation(rrow) is None:
            reasons.append('receiver_missing_orientation')
        if not rrow.get('pose_valid', True):
            rrej = [str(r) for r in (rrow.get('pose_rejection') or ()) if r]
            reasons.extend([f"receiver_pose_rejected:{r}" for r in rrej] or ['receiver_pose_invalid'])
        geom_qual = (rrow.get('asset') or {}).get('geometry_quality', 'fit')
        mv_qual_ok = geom_qual in ('conditional', 'fit') or (
            rrow.get('multiview_depth') and rrow.get('quality') in ('conditional', 'fit')
        )
        has_mv = bool(rrow.get('multiview_depth') or len(rrow.get('views') or {}) >= 2
                      or (rrow.get('asset') or {}).get('status') == 'supported')
        if not _usable_receiver(rrow) or not mv_qual_ok:
            if not rrow.get('visible_cameras') or rrow.get('tracking') in ('lost', 'uncertain', 'occluded', 'historical'):
                reasons.append(f"receiver_tracking:{rrow.get('tracking', 'unobserved')}")
            if rrow.get('edge_censored'):
                reasons.append('receiver_edge_censored')
            if rrow.get('thickness_uncertain') and not has_mv:
                reasons.append('receiver_single_view_thickness_uncertain')
            elif rrow.get('quality') not in ('conditional', 'fit'):
                reasons.append(f"receiver_quality:{rrow.get('quality', 'unknown')}")
            elif not mv_qual_ok:
                reasons.append(f"receiver_asset_geometry_quality:{geom_qual}")
            else:
                reasons.append('receiver_geometry_unverified')
    if placement_reason and not any(r != 'held_size_unmeasured' for r in reasons):
        reasons.append(placement_reason)
    reasons = list(dict.fromkeys(reasons)) or ['receiver_geometry_unavailable']
    sid_txt = repr(sid) if sid else "current snapshot_id"
    if reasons == ['held_size_unmeasured']:
        hrow = rows.get(uid, {})
        harm = hrow.get('held_by') or (hrow.get('attachment') or {}).get('arm')
        next_step = (
            f"Held object {uid!r} lacks a measured 3D size_m needed to compute automatic receiver clearance on {ruid!r}{rlabel_txt}. "
            f"Localize {uid!r} across calibrated views on snapshot_id={sid_txt}, or pass an explicit OBJECT-frame place_pose / delta_xyz_m."
        )
        info = dict(
            subject='held_object',
            held_uid=uid,
            label=hrow.get('label'),
            holding_arm=harm,
            held_by=hrow.get('held_by'),
            receiver_uid=ruid,
            snapshot_id=sid,
            visible_cameras=list(hrow.get('visible_cameras') or ()),
            reasons=reasons,
            next_step=next_step,
        )
        _raise_rejected(
            f"{base_msg} [subject='held_object'; held_uid={uid!r}; reasons={reasons}]. Next: {next_step}",
            {'transform_rejection': info},
        )
    next_step = (
        f"Held object {uid!r} pose is valid, but receiver {ruid!r}{rlabel_txt} failed check ({reasons}). "
        f"Re-localize {ruid!r} across calibrated views on snapshot_id={sid_txt} via locate(method='segment', snapshot_id={sid_txt}, ...) "
        f"(camera omitted for multi-view), or pass an explicit OBJECT-frame place_pose / delta_xyz_m measured via twin_query(coordinates/crops)."
    )
    info = dict(
        subject='receiver',
        held_uid=uid,
        held_pose_valid=True,
        receiver_uid=ruid,
        receiver_label=rlabel,
        snapshot_id=sid,
        visible_cameras=list(rrow.get('visible_cameras') or ()),
        reasons=reasons,
        next_step=next_step,
    )
    _raise_rejected(
        f"{base_msg} [subject='receiver'; held_uid={uid!r} ok; receiver_uid={ruid!r}{rlabel_txt}; reasons={reasons}]. Next: {next_step}",
        {'transform_rejection': info},
    )


def _annotate_transform_telemetry(
    detail: dict,
    req: dict,
    target_pose: list[float],
    new_tcp_rot: np.ndarray,
    *,
    obj_rot: np.ndarray | None = None,
    ep=None,
    arm: str | None = None,
    arm_state=None,
) -> None:
    if 'pivot' in req:
        detail['tcp_tilt_from_vertical_deg'] = round(
            float(np.degrees(np.arccos(np.clip(new_tcp_rot[2, 2], -1.0, 1.0)))), 1
        )
        detail['tcp_quaternion_wxyz'] = (
            Rotation.from_matrix(new_tcp_rot).as_quat(scalar_first=True).round(6).tolist()
        )
        if obj_rot is not None:
            detail['object_tilt_from_vertical_deg'] = round(
                float(np.degrees(np.arccos(np.clip(obj_rot[2, 2], -1.0, 1.0)))), 1
            )
        return

    if not arm or 'feature_world' not in req or 'target_world' not in req:
        return
    goal = _finite_vec3(detail.get('feature_goal_world'))
    if goal is None:
        return
    robot = getattr(getattr(ep, 'twin', None), 'robot', None)
    gap = _opening(arm_state) if isinstance(arm_state, dict) else _arm_num(arm_state, 'gripper_opening_m')
    cframe = arm_state.get('control_frame') if isinstance(arm_state, dict) else getattr(arm_state, 'control_frame', None)
    if not cframe:
        env = getattr(getattr(ep, 'description', None), 'environment', None)
        cframe = next((getattr(a, 'control_frame', None) for a in getattr(env, 'arms', ()) if a.name == arm), None)
    corners, fixed = distal_hand_envelope_in_site(robot, arm, gap, fallback_x5=cframe == 'x5_grasp_site')
    if not len(corners):
        return

    # Signed distance from the leading hand plane to the feature, positive tip-first.
    offsets = corners @ new_tcp_rot.T
    tcp = np.asarray(target_pose[:3], float)
    lowest = float(tcp[2] + offsets[:, 2].min())
    detail['hand_lowest_world_z_m'] = round(lowest, 4)
    detail['feature_clearance_below_hand_m'] = round(float(lowest - goal[2]), 4)
    axis = np.array([0., 0., -1.])
    if 'target_axis_world' in req:
        vector = _finite_vec3(req['target_axis_world'])
        norm = np.linalg.norm(vector) if vector is not None else 0.
        if not np.isfinite(norm) or norm < 1e-9:
            return
        axis = np.asarray(vector) / norm
    projection = offsets @ axis
    clearance = float((goal - tcp) @ axis - projection.max())
    detail['feature_clearance_along_axis_m'] = round(clearance, 4)
    if clearance < .010 - 1e-12:
        part = ('fixed accessory (such as the wrist-camera housing)'
                if len(fixed) and projection[-len(fixed):].max() == projection.max() else 'wrist or fingers')
        detail['non_tip_prominence_warning'] = (
            f'Feature lead over the {part} along the contact axis is {clearance * 1000:+.1f} mm. '
            'Check the approach path and increase tip overhang or reorient the wrist before contact.'
        )


def _transform(req, rows, arms, sid, *, ep=None, state_version=None, profile=None):
    if 'xyz_m' in req:
        axes = _approach_axes(req['approach'], np.asarray(req['jaw_axis'], float))
        target = _site(np.asarray(req['xyz_m']), axes)
        return dict(tcp_pose=target, euler_xyz_rad=target[3:], axes_world=dict(zip('xyz', axes.T.tolist()))), arms
    if 'arm' in req and not req.get('held_uid') and not req.get('uid'):
        arm = req['arm']
        if arm not in arms:
            raise RequestRejected(f"Choose an available arm from {list(arms)}.")
        if not ('pivot' in req or ('feature_world' in req and 'target_world' in req)):
            raise RequestRejected("UID-free arm transform requires pivot or feature_world + target_world.")
        tcp = _wrist_matrix(arms[arm])
        if tcp is None:
            raise RequestRejected('A current finite control pose is required for an arm transform.')
        anchor, delta, detail = _feature_goal(req, None, tcp, [0., 0., 0.], profile=profile)
        ref = np.asarray(req['feature_world'] if 'feature_world' in req else req['pivot']['point_world'], float)
        new_tcp_rot = delta @ tcp[:3, :3]
        target = _site(anchor + delta @ (tcp[:3, 3] - ref), new_tcp_rot)
        _annotate_transform_telemetry(detail, req, target, new_tcp_rot, ep=ep, arm=arm, arm_state=arms[arm])
        if ep is not None:
            prev_ctx = active_held_target_context(ep, arm, arms[arm], rows)
            req_tgt_arm = _extract_requested_target(req)
            if prev_ctx is not None and req_tgt_arm is not None:
                ep.__dict__.setdefault('_held_target_contexts', {})[arm] = dict(
                    held_uid=prev_ctx.get('held_uid'),
                    label=prev_ctx.get('label'),
                    arm=arm,
                    origin_snapshot_id=sid,
                    origin_state_version=state_version,
                    origin_attachment_start_snapshot=prev_ctx.get('origin_attachment_start_snapshot'),
                    origin_tcp_pos=tcp[:3, 3].tolist(),
                    origin_tcp_rot=tcp[:3, :3].tolist(),
                    requested_target=req_tgt_arm,
                    reasons=[],
                    grip_unreliable=bool(prev_ctx.get('grip_unreliable', False)),
                    grip_confirmed=bool(prev_ctx.get('grip_confirmed', False)),
                    recent_mismatch_uids=[],
                    recent_conflict_uids=[],
                )
        return dict(tcp_pose=target, arm=arm, pose_source='arm_tcp', clearance_verified=False, **detail), [arm]
    uid = req.get('held_uid') or req['uid']
    row = rows.get(uid, {})
    arm, binding = row.get('held_by'), row.get('attachment') or {}
    center, rotation = np.asarray(row.get('xyz_m'), float), _current_rotation(row)
    propagated = row.get('pose_source') in ('kinematic', 'fused')
    if not is_held_transform_ready(uid, rows, arms, sid):
        _reject_held_transform(
            uid, row, req, rows, arms, sid,
            propagated=propagated, center=center, rotation=rotation,
            ep=ep, state_version=state_version,
        )
    tcp, detail = wrist(arms[arm]), {}
    if 'feature_world' in req or 'pivot' in req:
        goal, delta, detail = _feature_goal(req, center, tcp, row.get('size_m', [0]*3), profile=profile)
        if ep is not None:
            prev_ctx_h = active_held_target_context(ep, arm, arms[arm], rows)
            req_tgt_h = _extract_requested_target(req)
            if prev_ctx_h is not None and req_tgt_h is not None:
                ep.__dict__.setdefault('_held_target_contexts', {})[arm] = dict(
                    held_uid=uid,
                    label=row.get('label'),
                    arm=arm,
                    origin_snapshot_id=sid,
                    origin_state_version=state_version,
                    origin_attachment_start_snapshot=binding.get('start_snapshot'),
                    origin_tcp_pos=tcp[:3, 3].tolist(),
                    origin_tcp_rot=tcp[:3, :3].tolist(),
                    requested_target=req_tgt_h,
                    reasons=[],
                    grip_unreliable=False,
                    grip_confirmed=True,
                    recent_mismatch_uids=[],
                    recent_conflict_uids=[],
                )
    elif 'place_pose' in req or 'receiver_uid' in req:
        size = np.asarray(row.get('size_m'), float)
        if 'receiver_uid' in req and (req['receiver_uid'] == uid or size.shape != (3,) or not np.all(size > 0)
                                     or not np.isfinite(size).all()
                                     or _current_rotation(rows.get(req['receiver_uid'], {})) is None):
            _reject_receiver_transform('Use a distinct, fitted receiver and a measured object size.', uid, req, rows, size, sid, ep=ep)
        placement, place_reason = _placement_detail(req, rows, size, rotation, row=row)
        if placement is None:
            _reject_receiver_transform('Receiver geometry unavailable for estimated placement.', uid, req, rows, size, sid, placement_reason=place_reason, ep=ep)
        goal, delta = placement
        clear_held_target_contexts(ep, [arm])
    else:
        goal = center + req.get('delta_xyz_m', 0)
        delta = Rotation.from_euler('xyz', req.get('delta_rpy_rad', [0]*3)).as_matrix()
        clear_held_target_contexts(ep, [arm])
    new_tcp_rot = delta @ tcp[:3, :3]
    new_obj_rot = delta @ rotation
    target = _site(goal + delta @ (tcp[:3, 3] - center), new_tcp_rot)
    _annotate_transform_telemetry(
        detail, req, target, new_tcp_rot, obj_rot=new_obj_rot, ep=ep, arm=arm, arm_state=arms[arm]
    )
    return dict(tcp_pose=target, held_uid=uid, pose_source=row.get('pose_source'),
                object_goal_pose=_site(goal, new_obj_rot), clearance_verified=False, **detail), [arm]

def _views(req, rows, arms, manifest):
    from twin_rua.tools.scene.twin_coordinates import _projection, _read_calibration
    working = set()
    directions = ((1, 0), (-1, 0), (0, 1), (0, -1))
    if 'keep_clear_targets' in req:
        targets = req['keep_clear_targets']
        if not isinstance(targets, list) or not 1 <= len(targets) <= 2:
            raise RequestRejected('Supply one or two keep_clear_targets.')
        for target in targets:
            arm = target.get('arm') if isinstance(target, dict) else None
            if not isinstance(arm, str) or arm not in manifest['state']['arms']:
                raise RequestRejected('Each keep_clear_targets arm must be present in the current snapshot.')
            pose = target.get('pose')
            if (not isinstance(pose, (list, tuple)) or len(pose) != 6
                    or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) for v in pose)
                    or any(abs(float(a)) > 2 * np.pi for a in pose[3:])):
                raise RequestRejected('Each keep_clear_targets pose needs six finite values in metres and radians.')
            working.add(arm)
        directions += ((1, 1), (-1, 1), (1, -1), (-1, -1))
    row = rows.get(req.get('look_at_uid'), {})
    if 'look_at_uid' in req and (row.get('merged_into') or row.get('identity_state') == 'unresolved'
                                 or not row.get('pose_valid', True) or 'xyz_m' not in row):
        raise RequestRejected('Choose a resolved target with a current position or supply look_at_xyz_m.')
    point = np.asarray(req.get('look_at_xyz_m', row.get('xyz_m')), float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise RequestRejected('Require a finite 3D viewing target.')
    distance = req.get('distance_m', .25)
    for arm, state in arms.items():
        if arm in working:
            continue
        name = arm + '_wrist'
        if not (camera := _read_calibration(manifest, name)):
            continue
        k, optical, size = camera
        hand_eye = np.linalg.solve(wrist(state), optical)
        inverse = np.linalg.inv(hand_eye)
        for dx, dy in directions:
            z, x = np.array([dx, dy, -1.]), np.array([dy, -dx, 0.])
            z /= np.linalg.norm(z)
            x /= np.linalg.norm(x)
            goal = np.eye(4)
            goal[:3, :3] = np.column_stack((x, np.cross(z, x), z))
            goal[:3, 3] = point - distance*z
            tcp = goal @ inverse
            target = _site(tcp[:3, 3], tcp[:3, :3])
            tcp[:3, :3] = Rotation.from_euler('xyz', target[3:]).as_matrix()
            view = _projection(point, (k, tcp @ hand_eye, size))
            if view['valid']:
                yield dict(arm=arm, camera=name, pose=target, predicted_pixel_rc=view['pixel_rc'],
                           distance_m=distance, visibility_verified=False)

def _first_contact(uv, bounds, turn):
    """Clip all edges to each finger strip. Local +Y pushes forward and +Z points to its right."""
    u, v = uv.T
    edges = np.roll(uv, -1, axis=0) - uv
    du, dv = edges.T
    # A CCW polygon has its interior on the left, including at concave edges.
    winding = np.sign(u @ dv - v @ du)
    inward = winding * np.column_stack((-dv, du)) / np.maximum(np.hypot(du, dv)[:, None], 1e-12)
    desired = -.45 * np.clip(turn / 45, -1, 1) * (abs(v.min()) if turn > 0 else v.max())
    offsets = np.r_[0, desired, np.linspace(v.min(), v.max(), 41), bounds[:, :, 2].ravel(),
                    desired + bounds[:, :, 2].mean(axis=1)]
    low, high = bounds.transpose(1, 0, 2)
    lower, upper = (offsets[:, None, None] - side[:, 2, None] for side in (high, low))
    # Each strip's first point is an interior vertex or an intersection with either edge of the strip.
    forward = [np.where((v >= lower) & (v <= upper), u, np.inf)]
    for cut in (lower, upper):
        t = (cut - v) / np.where(dv == 0, np.nan, dv)
        forward.append(np.where((t >= 0) & (t <= 1), u + t*du, np.inf))
    travel = np.concatenate(forward, axis=2) - high[:, 1, None]
    lateral = np.concatenate(np.broadcast_arrays(v, lower, upper), axis=2)
    first = travel.min(axis=(1, 2))
    hits = travel <= first[:, None, None] + 1e-7
    a = np.where(hits, lateral, np.inf).min(axis=(1, 2))
    b = np.where(hits, lateral, -np.inf).max(axis=(1, 2))
    valid = np.isfinite(first) & (b-a <= np.ptp(bounds[:, :, 2]) + 1e-7)
    if turn:
        valid &= (b < -1e-5) if turn > 0 else (a > 1e-5)
    lever = (a+b)/2
    best, score = None, (np.inf, np.inf)
    for i in np.flatnonzero(valid):
        segment = bounds[np.nonzero(hits[i])[0][0]]
        # A strip can bridge a concavity. Its proposed resultant must lie on a physical boundary.
        point = np.array([first[i]+segment[1, 1], lever[i]])
        t = ((point-uv)*edges).sum(1) / np.maximum((edges*edges).sum(1), 1e-16)
        distance = np.linalg.norm(uv + t.clip(0, 1)[:, None]*edges - point, axis=1)
        normals = inward[(distance < 1e-7) & (inward[:, 0] > 0)]
        moments = point[0]*normals[:, 1] - point[1]*normals[:, 0]
        # Fit both moments to -desired, using the worst loaded face at a vertex.
        if len(moments) and np.all(turn * moments >= 0):
            torque = moments[np.argmax(abs(moments + desired))]
            rank = np.hypot(lever[i] - desired, torque + desired), abs(offsets[i])
            if rank < score:
                score, best = rank, (first[i], offsets[i], lever[i], segment, torque)
    return best

def _opening(state):
    return (state.get('metadata') or {}).get('gripper_opening_m', state.get('gripper_opening_m'))

def _pushes(ep, manifest, req, rows, arms, sign=1):
    from twin_rua.tools.scene.twin_coordinates import footprints
    uid = req.get('push_uid') or req['uid']
    obj, target = dict(uid=uid), req.get('target_uid')
    result = dict(snapshot_id=manifest['snapshot_id'], version=ep.twin.version, objects=[obj])
    footprints(ep, result, 'auto', None, target)
    shape, alignment, row = obj['footprint'], result.get('alignment'), rows.get(uid, {})
    live_coarse = (row.get('measurement_snapshot') == manifest['snapshot_id']
                   or (row.get('tracking') in ('fitted', 'tracked', 'refitted') and bool(shape.get('cameras_used'))))
    measured_coarse = (row.get('quality') == 'coarse' and live_coarse
                       and row.get('support_z_m') is not None and uid not in getattr(ep.twin, 'contact_since_fit', ()))
    if (not shape['valid'] or shape['clipped'] or not (shape['pose_reliable'] or measured_coarse)
            or not row or row.get('held_by') or not row.get('pose_valid', True) or len(shape['polygon_xyz_m']) < 3
            or row.get('identity_state') == 'unresolved' or (target and not alignment)):
        raise RequestRejected('Require an unheld, reliable or freshly measured complete footprint and a valid target.')
    support, top = shape['support_z_m'], shape['top_z_m']
    if support is None or top is None or top-support <= .005:
        raise RequestRejected('Need measured side height above finger clearance.')
    center = np.asarray(shape['centroid_xy_m'])
    delta = np.asarray(result['compare_footprint']['centroid_xy_m'] if target else req['target_xy_m']) - center
    distance = np.linalg.norm(delta)
    if not np.isfinite(distance) or distance < 1e-5:
        raise RequestRejected('Pure rotation needs a distinct tangential target_xy_m.')
    uncertain = not shape['pose_reliable'] or bool(target and (
        alignment['rotation_ambiguous'] or not result['compare_footprint']['pose_reliable']))
    turn = req.get('turn_deg', 0)
    if 'target_yaw_deg' in req:
        turn = (req['target_yaw_deg'] - shape['major_yaw_deg'] + 90) % 180 - 90
    elif target and 'turn_deg' not in req:
        if alignment['rotation_ambiguous']:
            raise RequestRejected('Ambiguous alignment. Verify the target and specify turn_deg.')
        turn = alignment['best_align_rotation_deg']
    d = delta / distance
    n = np.array([-d[1], d[0]])
    uv = (np.asarray(shape['polygon_xyz_m'])[:, :2] - center) @ np.column_stack((d, n))
    stroke = min(req.get('stroke_m', .03), distance)
    hands = (getattr(ep.twin, 'robot', None) or {}).get('arms', {})
    for arm, state in arms.items():
        geometry, gap = hands.get(arm, {}).get('hand', {}).get('contact_geometry', {}), _opening(state)
        if gap is None or not np.isfinite(gap) or not geometry.get('fingers'): continue
        shift = gap - geometry['reference_opening_m']
        bounds = np.concatenate([np.asarray(f.get('finger_segments_m') or [f['finger_bounds_m']]) + shift * np.asarray(f['translation_per_gap_m']) for f in geometry['fingers'].values()])
        if not np.isfinite(bounds).all() or np.any(bounds[:, 0] > bounds[:, 1]): continue
        min_z_offset = -bounds[:, 1, 0].max()  # TCP +X points down.
        z = support + .005 - min_z_offset
        ax, b = _approach_axes([0, 0, -1], sign * np.r_[d, 0]), bounds.copy()
        if sign < 0: b[:, :, 1:] = -b[:, ::-1, 1:]
        active = b[z - b[:, 1, 0] < top]
        if not len(active):
            continue
        eff_turn, trans_fallback = turn, False
        hit = _first_contact(uv, active, turn)
        if (hit is None and turn and not shape['pose_reliable']
                and 'turn_deg' not in req and 'target_yaw_deg' not in req and distance > .06):
            hit = _first_contact(uv, active, 0)
            if hit is not None:
                eff_turn, trans_fallback = 0, True
        if not hit:
            continue
        travel, offset, lever, (lo, hi), normal_torque = hit
        contact_z, contact, stage = (z-hi[0] + min(top, z-lo[0]))/2, center + (travel+hi[1])*d + lever*n, uv[:, 0].min() - b[:, 1, 1].max() - .015
        site = lambda u, height=z, o=offset, a=ax: _site(np.r_[center + u*d + o*n, height], a)
        extra_push = {'translation_only_fallback': True} if trans_fallback else {}
        yield dict(arm=arm, push_uid=uid, centroid_xy_m=center.tolist(), push_direction_xy=d.tolist(),
                   contact_xyz_m=[*contact, contact_z], lever_arm_m=lever, torque_per_force_m=-lever,
                   predicted_turn_sign=int(np.sign(round(-lever, 5))), turn_deg=eff_turn, support_clearance_m=.005,
                   normal_torque_per_force_m=normal_torque, alignment_uncertain=uncertain, pose_reliable=shape['pose_reliable'], contact_height_m=contact_z,
                   approach_pose=site(stage, top + .015 - min_z_offset), stage_pose=site(stage), contact_pose=site(travel), push_pose=site(travel+stroke), stroke_m=stroke, verified_motion_effect=False, **extra_push)

def _preview_moves(ep, moves, state):
    reports, result = [], {}
    for i in range(0, len(moves), MAX_PREVIEW_CANDIDATES):
        result = ep.reach_tools.preview_candidates(moves[i:i + MAX_PREVIEW_CANDIDATES])
        if result.get('state_version', state) != state or ep.state.state_version != state:
            raise RequestRejected('The preview used a different state. Recheck the current snapshot.')
        reports.extend(result.pop('results'))
    return result, iter(reports)


def _check_working_arm(ep, plans, targets, options, state, *, preferred_arm=None):
    """Pair the highest-margin reachable views with each independent working pose."""
    for plan in plans:
        plan.update(working_arm_clear=False, joint_move_steps=None)
    reachable_plans = [p for p in plans if p['reachable']]
    if preferred_arm is not None:
        pref = [p for p in reachable_plans if p['arm'] == preferred_arm]
        other = [p for p in reachable_plans if p['arm'] != preferred_arm]
        selected = [p for pair in zip(pref, other) for p in pair]
        selected.extend(pref[len(other):] if len(pref) >= len(other) else other[len(pref):])
        selected = selected[:8]
    else:
        selected = reachable_plans[:8]
    moves = [dict(targets=[dict(arm=p['arm'], pose=p['pose']), dict(arm=t['arm'], pose=t['pose'])], **options)
             for p in selected for t in targets]
    _, reports = _preview_moves(ep, moves, state)
    for plan in selected:
        checks = [next(reports) for _ in targets]
        failures = [dict(target_index=i, arm=t['arm'], reason=r.get('reason'))
                    for i, (t, r) in enumerate(zip(targets, checks), 1) if not (r['evaluated'] and r['feasible'])]
        if failures:
            plan['working_arm_reasons'] = failures
        else:
            steps = [r.get('planned_native_steps') for r in checks]
            plan.update(working_arm_clear=True,
                        joint_move_steps=max(steps) if None not in steps else None)
    plans.sort(key=lambda p: (not p['reachable'], not p['working_arm_clear'],
                              preferred_arm is not None and p['arm'] != preferred_arm,
                              p['vantage_steps'] if p['vantage_steps'] is not None else 999,
                              -p['min_margin_rad'], p['travel_m']))


def _synthesize(ep, manifest, mode, req, options, *, requested_arm=None):
    arms = manifest['state']['arms']
    pref_arm = None
    if mode == 'look_at':
        inner_arm = req.get('arm')
        if requested_arm is not None and inner_arm is not None and requested_arm != inner_arm:
            raise RequestRejected("Top-level kinematics.arm and kinematics.look_at.arm disagree.")
        pref_arm = inner_arm if inner_arm is not None else requested_arm
        if pref_arm is not None and (not isinstance(pref_arm, str) or pref_arm not in arms):
            raise RequestRejected(f"Unknown arm {pref_arm!r}; available arms: {list(arms)}.")
    rows, extra = {}, {}
    sid, state = manifest['snapshot_id'], manifest['state_version']
    arm_direct_feature = mode == 'transform' and 'arm' in req and not req.get('held_uid') and not req.get('uid')
    if arm_direct_feature:
        latest = getattr(ep, 'latest_snapshot', None) or {}
        if latest.get('snapshot_id', sid) != sid or latest.get('state_version', state) != state:
            raise RequestRejected('Use the current published snapshot for motion synthesis.')
    elif mode != 'transform' or 'xyz_m' not in req:
        latest = getattr(ep, 'latest_snapshot', None) or {}
        if getattr(ep.twin, 'snapshot_id', sid) != sid or latest.get('snapshot_id', sid) != sid:
            raise RequestRejected('Use the current published snapshot for motion synthesis.')
        rows, source, _, _ = ep.twin.rows_at(sid, state)
        if source != sid or getattr(ep.twin, 'state_version', state) != state:
            raise RequestRejected('Wait for a matching current Twin publication.')
    if mode == 'transform':
        extra, selected = _transform(
            req, rows, arms, sid, ep=ep, state_version=state,
            profile=options.get('profile'),
        )
        turn = abs(extra.get('turn_rad', 0.))
        if .02 <= turn < .12 and 'orientation_tolerance_rad' not in options:
            options = {'profile': 'precision', **options, 'orientation_tolerance_rad': max(.02, round(.35 * turn, 3))}
        plans = [dict(arm=arm, pose=extra['tcp_pose']) for arm in selected]
        if 'xyz_m' in req:
            for plan in plans:
                if warning := _advice(ep, plan['arm'], plan['pose']):
                    plan['grasp_stability_warning'] = warning
    else:
        busy = {r.get('held_by') for r in rows.values()}
        busy.update(a.get('arm') for r in rows.values() if (a := r.get('attachment'))
                    and a.get('state') in ('candidate', 'suspect', 'confirmed'))
        available = {k: v for k, v in arms.items() if k not in busy}
        models = getattr(ep.reach_tools, 'opening_models', {})
        def obstructed(arm, measured):
            cmd, gap = measured.get('gripper_command'), _opening(measured)
            minimum = models.get(arm, {}).get('min_opening_m', .0008)
            return cmd is not None and cmd < .15 and gap is not None and gap > minimum + .0032
        free = {k: v for k, v in available.items() if not obstructed(k, v)}
        if mode == 'transfer':
            from .transfer import transfer
            result = transfer(ep, req, rows, free, options, state, sid)
            if not free and available:
                result['obstructed_untracked'] = True
            return result
        if not free and available:
            free, extra = available, dict(obstructed_untracked=True)
        candidates = _views(req, rows, free, manifest) if mode == 'look_at' else _pushes(ep, manifest, req, rows, free)
        plans = [dict(plan, **extra) for plan in candidates]
    if ep.state.state_version != state:
        raise RequestRejected('State changed during synthesis. Recheck the current snapshot.')
    if not plans:
        raise RequestRejected('No eligible arm with current calibration and usable contact or viewing geometry.')
    roles = ('approach_pose', 'stage_pose', 'contact_pose', 'push_pose') if mode == 'push' else ('pose',)
    keep_clear = req.get('keep_clear_targets') if mode == 'look_at' else None
    explicit_prec = any(k in options for k in ('profile', 'position_tolerance_m', 'orientation_tolerance_rad'))
    def _role_opts(p, key):
        if explicit_prec or mode == 'look_at':
            return dict(options)
        dist_m = float(np.linalg.norm(np.subtract(p[key][:3], arms[p['arm']]['control_pose']['position'])))
        if mode == 'transform':
            loaded = bool(req.get('held_uid') or req.get('uid'))
            prof = 'precision' if (req.get('pivot') or dist_m <= (0.045 if loaded else 0.055)) else 'approach'
            return {**options, 'profile': prof}
        if mode == 'push':
            prof = 'precision' if (key in ('contact_pose', 'push_pose') and dist_m <= 0.055) else 'approach'
            return {**options, 'profile': prof}
        return dict(options)
    def _eval(cands):
        role_opts_by_cand = [{key: _role_opts(p, key) for key in roles} for p in cands]
        moves = [dict(targets=[dict(arm=p['arm'], pose=p[key])], **r_map[key])
                 for p, r_map in zip(cands, role_opts_by_cand, strict=True) for key in roles]
        res, it = _preview_moves(ep, moves, state)
        for p, r_map in zip(cands, role_opts_by_cand, strict=True):
            a = p['arm']; ck = {k: next(it) for k in roles}; ok = {k: bool(r['evaluated'] and r['feasible']) for k, r in ck.items()}
            p.update(preview=ok, reachable=all(ok.values()), min_margin_rad=min(r.get('targets', {}).get(a, {}).get('min_margin_rad') or 0 for r in ck.values()),
                     travel_m=float(np.linalg.norm(np.subtract(p[roles[0]][:3], arms[a]['control_pose']['position']))),
                     reasons={k: r.get('reason') for k, r in ck.items() if not ok[k]})
            if mode == 'push':
                role_eff = {k: _effective_move_options(ep, r_map[k]) for k in roles}
                p['role_move_options'] = {k: role_eff[k][0] for k in roles}
                p['verified_move_options'] = deepcopy(role_eff['push_pose'][0])
                if p['reachable']:
                    p['moves'] = {
                        k: {'targets': [{'arm': a, 'pose': list(p[k])}], **role_eff[k][1]}
                        for k in roles
                    }
            else:
                verified_p, copy_p = _effective_move_options(ep, r_map['pose'])
                p['verified_move_options'] = verified_p
                if p['reachable']:
                    p['move'] = {'targets': [{'arm': a, 'pose': list(p['pose'])}], **copy_p}
            if keep_clear:
                p['vantage_steps'] = ck['pose'].get('planned_native_steps')
            if blocked := next((r for r in ck.values() if r.get('post_release_lift_blocked')), None):
                p['failed_stage'] = 'post_release_vertical_lift'
                p['post_release_lift_blocked'] = True
                for extra_key in ('post_release_vertical_lift', 'requested_target_direct_feasible',
                                  'safe_retraction_alternatives'):
                    if extra_key in blocked:
                        p[extra_key] = deepcopy(blocked[extra_key])
            else:
                for r in ck.values():
                    if r.get('post_release_vertical_lift'):
                        p.setdefault('post_release_vertical_lift', deepcopy(r['post_release_vertical_lift']))
                        break
                if not p.get('reachable') and 'failed_stage' not in p:
                    if failed := next((r for r in ck.values() if not (r['evaluated'] and r['feasible']) and r.get('failed_stage')), None):
                        p['failed_stage'] = failed['failed_stage']
        return res
    result = _eval(plans)
    if mode == 'push' and not any(p['reachable'] for p in plans) and (flips := [dict(p, **extra) for p in _pushes(ep, manifest, req, rows, free, -1)]):
        result = _eval(flips); plans.extend(flips)
    plans.sort(key=lambda p: (not p['reachable'],
                              pref_arm is not None and p['arm'] != pref_arm,
                              -p['min_margin_rad'], p['travel_m']))
    scope = 'independent_paths_from_current_measured_state'
    if keep_clear:
        _check_working_arm(ep, plans, keep_clear, options, state, preferred_arm=pref_arm)
        for p in plans:
            p['stay_parked_recommended'] = bool(
                p['reachable'] and p['working_arm_clear'] and not extra.get('obstructed_untracked'))
        scope = 'dual_arm_coexistence_from_current_measured_state'
    out_synth = dict(result, **extra, mode=mode, solver='native_path_preview', physical_steps=0,
                     preview_scope=scope,
                     best=plans[0] if plans[0]['reachable'] else None, candidates=plans,
                     verified_move_options=deepcopy((plans[0]['verified_move_options'])),
                     profile_note=PROFILE_NOTE)
    if pref_arm is not None:
        out_synth['requested_arm'] = pref_arm
        out_synth['requested_arm_best'] = next(
            (deepcopy(p) for p in plans if p.get('arm') == pref_arm and p.get('reachable')),
            None,
        )
        if not any(p.get('arm') == pref_arm for p in plans):
            kc_arms = {t.get('arm') for t in (keep_clear or ()) if isinstance(t, dict)}
            if pref_arm in kc_arms:
                reason = f"Arm {pref_arm!r} is listed in keep_clear_targets as a working arm; evaluated other eligible observing arm(s)."
            elif pref_arm not in free:
                reason = f"Arm {pref_arm!r} is currently holding or obstructed; evaluated other eligible observing arm(s)."
            else:
                reason = f"Arm {pref_arm!r} has no calibrated {pref_arm}_wrist camera or valid viewing geometry in this snapshot; evaluated other eligible observing arm(s)."
            out_synth['requested_arm_note'] = reason
    if mode == 'transform' and 'xyz_m' in req:
        poses_by_arm = {p['arm']: [p['pose']] for p in plans if 'arm' in p and 'pose' in p}
        verdicts_by_arm = {p['arm']: [p] for p in plans if 'arm' in p}
        if target_chk := attach_held_target_check(ep, manifest, poses_by_arm, verdicts_by_arm):
            out_synth['held_target_check'] = target_chk
    return out_synth

def _advice(ep, arm, target, rows=None):
    twin = getattr(ep, 'twin', None)
    return grasp_advice(rows if rows is not None else getattr(twin, 'rows', {}).copy(), target, arm, getattr(twin, 'robot', None))

def preview_guard(episode, request):
    """Snapshot the request's object dependencies without locking across native IK."""
    twin = getattr(episode, 'twin', None)
    state = getattr(getattr(episode, 'state', None), 'state_version', None)
    sources = [request, *(v for v in request.values() if isinstance(v, dict))]
    uids = {v for src in sources for k,v in src.items() if k == 'uid' or k.endswith('_uid')}
    if uids and hasattr(twin, 'focus'):
        twin.focus(uids)
    version = getattr(twin, 'version', None)
    sid = getattr(twin, 'snapshot_id', None)
    latest_sid = (getattr(episode, 'latest_snapshot', None) or {}).get('snapshot_id')
    tx = request.get('transform', {}) if isinstance(request.get('transform'), dict) else {}
    held = tx.get('held_uid') or tx.get('uid')
    arm_tx = bool(tx.get('arm') and not held)
    def snapshot(keys=None):
        rows = getattr(twin, 'rows', {})
        data = rows if keys is None else {u: rows.get(u) for u in keys}
        if held and keys is not None and (arm := rows.get(held, {}).get('held_by')):
            data.update((u,r) for u,r in rows.items() if arm in (r.get('held_by'), r.get('attachment', {}).get('arm')))
        return json.dumps(data, sort_keys=True, default=lambda a: a.tolist())
    prior = snapshot(uids)
    # Providers without a change ledger must show which rows changed on a version bump.
    fallback = snapshot() if uids and version is not None and not hasattr(twin, 'change_history') else None
    def check():
        opaque = fallback is not None and twin.version != version and fallback == snapshot()
        latest = getattr(episode, 'latest_snapshot', None) or {}
        if (state is not None and episode.state.state_version != state
                or held and (twin.snapshot_id != sid or latest.get('snapshot_id', sid) != sid)
                or arm_tx and (latest.get('snapshot_id') != latest_sid or (state is not None and latest.get('state_version', state) != state))
                or opaque or snapshot(uids) != prior):
            raise RequestRejected('State changed during preview. Recheck the current snapshot.')
    return check

def prepare_preview(episode, manifest, request):
    """Run zero-step stationary multi-view upgrades BEFORE taking any preview_guard snapshot."""
    twin = getattr(episode, 'twin', None)
    state_ver = getattr(getattr(episode, 'state', None), 'state_version', None)
    if hasattr(twin, 'burst_multiview_upgrade') and isinstance(manifest, dict) and manifest.get('state_version') == state_ver:
        sources = [request, *(v for v in request.values() if isinstance(v, dict))]
        uids = [v for src in sources for k, v in src.items() if isinstance(v, str) and (k == 'uid' or k.endswith('_uid'))]
        if uids:
            twin.burst_multiview_upgrade(getattr(episode, 'env', None), uids, snapshot_id=manifest.get('snapshot_id'))

def query(episode, manifest, request):
    episode.require_active()
    prepare_preview(episode, manifest, request)
    check = preview_guard(episode, request)
    result = _preview(episode, manifest, request)
    check()
    if result.get('state_version', manifest['state_version']) != manifest['state_version']:
        raise RequestRejected('State changed during preview. Recheck the current snapshot.')
    return result

def _preview(episode, manifest, request):
    state = episode.state
    if manifest["state_version"] != state.state_version:
        latest = getattr(episode, "latest_snapshot", None) or {}
        sid = latest.get("snapshot_id")
        if (latest.get("state_version") == state.state_version and isinstance(sid, str)
                and sid and sid != manifest.get("snapshot_id")):
            raise RequestRejected(
                f"The requested snapshot is stale for native IK. Verify the target in snapshot_id={sid} "
                "before retrying, or use capture_scene if you need another view."
            )
        raise RequestRejected("Capture the current state for native IK reachability.")
    move_options = {k: request[k] for k in MOVE_OPTIONS if k in request}
    requested_arm = request.get("arm")
    if requested_arm is not None and (not isinstance(requested_arm, str) or requested_arm not in state.arms):
        raise RequestRejected(f"Unknown arm {requested_arm!r}; available arms: {list(state.arms)}.")
    for mode in ('transform', 'push', 'look_at', 'transfer'):
        if mode in request:
            return _synthesize(episode, manifest, mode, request[mode], move_options, requested_arm=requested_arm)
    rows = None
    eval_arms = list(state.arms)
    if "uid" in request:
        rows, _, _, _ = episode.twin.rows_at(manifest["snapshot_id"], state.state_version)
        if request["uid"] not in rows:
            raise RequestRejected("Choose a UID in this snapshot or supply a pose.")
        row_obj = rows[request["uid"]]
        r_size = np.asarray(row_obj.get('size_m'), float)
        if r_size.shape != (3,) or not np.isfinite(r_size).all() or min(r_size) <= 0:
            raise RequestRejected("Measure three positive object dimensions before planning a grasp, or supply a pose.")
        try:
            r_rot = _rotation(row_obj)
        except (ValueError, TypeError):
            r_rot = np.eye(3)
        goal, place_reason = _placement_detail(request, rows, r_size, r_rot, row=row_obj)
        plans = _grasp_targets(episode, rows, request, goal_override=goal)
        result, reports, targets = _preview_grasps(episode, plans, move_options, rows=rows, request=request, place_reason=place_reason)
    else:
        # Evaluate the requested arm first so unrequested arms cannot exhaust the batch preview deadline ahead of it.
        if requested_arm is not None:
            eval_arms = [requested_arm] + [a for a in state.arms if a != requested_arm]
        targets = request.get("poses") or request.get("waypoints") or [request["pose"]]
        candidates = _candidates(state, targets, arms=eval_arms, **move_options)
        result = episode.reach_tools.preview_candidates(candidates)
        reports = zip(candidates, result.pop('results'), strict=True)
    verified_opts, copy_opts = _effective_move_options(episode, move_options)
    explicit_prec = any(k in move_options for k in ('profile', 'position_tolerance_m', 'orientation_tolerance_rad'))
    answers = {}
    for arm in eval_arms:
        answers[arm] = []
        for index, _ in enumerate(targets, 1):
            candidate, report = next(reports)
            verdict = dict(report.get("targets", {}).get(arm, {}),
                           reachable=report["feasible"], evaluated=report["evaluated"],
                           reason=report.get("reason"), cache_hit=report.get("cache_hit", False))
            if "uid" not in request and verdict["reachable"]:
                verdict["move"] = {"targets": [{"arm": arm, "pose": list(candidate["targets"][0]["pose"])}], **copy_opts}
            if "sidestep_plan" in report:
                verdict["sidestep_plan"] = report["sidestep_plan"]
            if verdict["reachable"] and (verdict.get("grasp_closure") or {}).get("feasible") is False:
                verdict["grasp_closure"] = dict(verdict["grasp_closure"], advice=(
                    "Full jaw closure is blocked at this pose. Change the approach or use a supported relay."
                ))
            for extra_key in ("grasp_span_exceeds_opening", "failed_stage", "post_release_lift_blocked",
                              "pregrasp_post_release_lift_blocked",
                              "grasp_pose_direct_feasible", "post_release_vertical_lift",
                              "requested_target_direct_feasible", "safe_retraction_alternatives",
                              "recovery_search_skipped", "requested_target_recovery_search_skipped"):
                if extra_key in report:
                    verdict[extra_key] = report[extra_key]
            if 'poses' in request:
                verdict['input_index'] = index
            if verdict['reachable'] and (warning := _advice(episode, arm, candidate['targets'][0]['pose'], rows)):
                verdict['grasp_stability_warning'] = warning
            if alternative := report.get("nearest_feasible_alternative"):
                retry = alternative.get("move", {})
                if retry and any(k in candidate or k in retry for k in MOVE_OPTIONS):
                    target = {**candidate["targets"][0], "pose": retry["targets"][0]["pose"]}
                    alternative = {**alternative, "move": {**candidate, "targets": [target]}}
                verdict["nearest_feasible_alternative"] = alternative
            answers[arm].append(verdict)
        if (os.environ.get("RD_TWIN_TRANSIT_GUARD", "0").strip().casefold() in ("1", "true", "on")
                and not any(v["reachable"] for v in answers[arm])):
            for verdict in answers[arm]:
                if str(verdict.get("reason") or "") in ("joint_jump", "joint_limit", "ik_branch"):
                    arm_st = state.arms.get(arm)
                    cp = getattr(arm_st, "control_pose", None) if arm_st is not None else None
                    pos = getattr(cp, "position", None) if cp is not None else None
                    retract_xyz = [round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(pos[2]) + 0.08, 4)] if pos is not None and len(pos) == 3 else None
                    verdict["rebranch_hint"] = {
                        "reason": verdict.get("reason"),
                        "same_branch_retract_xyz_m": retract_xyz,
                        "guidance": (
                            "Native path blocked by IK branch/joint jump; first retract briefly along the current branch "
                            "(e.g. +0.08 m Z) or move through an intermediate neutral waypoint / switch arm instead of repeating the same pose."
                        ),
                    }
                    break
        if 'poses' in request:
            feasible = (v for v in answers[arm] if v['evaluated'] and v['reachable'])
            best = max(feasible, key=lambda v: v['min_margin_rad'] if v.get('min_margin_rad') is not None else -np.inf,
                       default={})  # Prefer joint clearance, preserving input order on ties.
            result.setdefault('best_feasible_index', {})[arm] = best.get('input_index')
    # A direct reach makes moving the idle arm unnecessary for this target only.
    for i in range(len(targets)):
        if not any(arm_reports[i]["reachable"] for arm_reports in answers.values()):
            continue
        for arm, arm_reports in answers.items():
            if requested_arm is not None and arm == requested_arm:
                continue
            verdict = arm_reports[i]
            if not verdict["reachable"]:
                verdict.pop("sidestep_plan", None)
                verdict.get("targets", {}).get(arm, {}).pop("sidestep_plan", None)
    if requested_arm is not None and requested_arm in answers:
        answers = {requested_arm: answers[requested_arm], **{k: v for k, v in answers.items() if k != requested_arm}}
    default_grasp_opts = result.pop('_default_grasp_move_options', None)
    out_preview = dict(result, solver="native_path_preview", physical_steps=0, arms=answers, targets=targets,
                       scope="Each evaluated target uses the native move path from the current measured state.",
                       profile_note=PROFILE_NOTE)
    coupled_top = (out_preview.get("coupled_plan") or [None])[0]
    if "uid" in request and not explicit_prec:
        grasp_opt = ((coupled_top.get("stage_move_options") or {}).get("grasp")
                     if isinstance(coupled_top, dict) else None)
        out_preview["verified_move_options"] = deepcopy(grasp_opt or default_grasp_opts or verified_opts)
    else:
        out_preview["verified_move_options"] = verified_opts
    if requested_arm is not None and requested_arm in answers:
        req_reports = answers[requested_arm]
        out_preview["requested_arm"] = requested_arm
        out_preview["requested_arm_result"] = deepcopy(
            req_reports[0] if "pose" in request and len(req_reports) == 1 else req_reports
        )
        if "poses" in request:
            out_preview["requested_arm_best_feasible_index"] = (
                (out_preview.get("best_feasible_index") or {}).get(requested_arm)
            )
    if "uid" not in request:
        poses_by_arm = {arm: list(targets) for arm in answers}
        if target_chk := attach_held_target_check(episode, manifest, poses_by_arm, answers, out_preview.get('best_feasible_index')):
            out_preview['held_target_check'] = target_chk
    return out_preview

def summaries(episode, objects):
    state = episode.state
    for obj in objects:
        if not obj.get("uid") or "xyz_m" not in obj or not obj.get("visible_cameras"):
            continue
        target = list(obj["xyz_m"]) + TOP_DOWN
        results = episode.reach_tools.preview_candidates(
            _candidates(state, [target], grasp=True, opening_models=episode.reach_tools.opening_models), cached_only=True)["results"]
        cached = {arm: [report["feasible"], report.get("targets", {}).get(arm, {}).get("min_margin_rad")]
                  for arm, report in zip(state.arms, results, strict=True) if report["evaluated"]}
        if cached:
            obj["reach"] = cached
