"""Fixed-layer operations for task tools: grasp pose, finger clearance, grasp candidates, held-part
relation, slip check, lift test, work-end relations, work-end -> gripper targets, stage methods.

Pure NumPy. World frame, metres. Gripper frame = (x tool/approach, y jaw, z = x cross y) at sparse's grasp
reference; sparse targets are {target_points: [p0, p1], orientation_point} with p0 = ref - 0.02*jaw (link8 side)
and orientation_point = ref - 0.1*tool. Dimensions from assets/geometry/calibration_notes.md.
"""
import numpy as np

FRONT_TIP = np.array([0.01257, -0.000002, -0.00014012])
PAD_CENTER = np.array([0.00507, -0.000002, -0.00144044])
PAD_X = (-0.00243, 0.01257)          # flat inner pad face along the tool axis, relative to the reference
PAD_LEN = PAD_X[1] - PAD_X[0]        # 15 mm
MAX_GAP_MM = 88.8
TABLE_Z = 0.765
POSE_HALF = 0.02


# ----------------------------------------------------------------------------- frames and targets
def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def frame(tool, jaw):
    x = unit(tool)
    y = np.asarray(jaw, float) - (np.asarray(jaw, float) @ x) * x
    y = unit(y)
    return np.stack([x, y, np.cross(x, y)], 1)


def target_dict(ref, R):
    ref = np.asarray(ref, float)
    return {'target_points': [(ref - POSE_HALF * R[:, 1]).tolist(), (ref + POSE_HALF * R[:, 1]).tolist()],
            'orientation_point': (ref - 0.1 * R[:, 0]).tolist(), 'contact_constraint': None}


def target_frame(t):
    p0, p1 = np.asarray(t['target_points'][0], float), np.asarray(t['target_points'][1], float)
    ref = (p0 + p1) / 2
    return ref, frame(ref - np.asarray(t['orientation_point'], float), p1 - p0)


def state_frame(s):
    return np.asarray(s['grasp_point'], float), frame(s['tool_axis'], s['jaw_axis'])


def rotation_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def rodrigues(axis, angle):
    k = unit(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def align_rotation(a, b):
    """Smallest rotation taking unit vector a to unit vector b."""
    a, b = unit(a), unit(b)
    c = np.clip(a @ b, -1, 1)
    if c > 1 - 1e-9:
        return np.eye(3)
    if c < -1 + 1e-9:
        perp = unit(np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0]))
        return rodrigues(perp, np.pi)
    return rodrigues(np.cross(a, b), np.arccos(c))


REGIONS = {'front_tip': FRONT_TIP, 'distal_pad': PAD_CENTER, 'distal_pad_bbox_center': PAD_CENTER,
           'grasp_reference': np.zeros(3)}


def grasp_pose(work_point, approach_axis, jaw_axis, region='distal_pad', opening_mm=None):
    """sparse target that puts the chosen finger region at work_point with the given approach and jaw axes.

    Returns {'ee_target', 'reference', 'frame', 'finger_pads' (two world OBBs), 'fingertip_points'}.
    """
    R = frame(approach_axis, jaw_axis)
    ref = np.asarray(work_point, float) - R @ REGIONS[region]
    out = {'ee_target': target_dict(ref, R), 'reference': ref.tolist(), 'frame': R.tolist(), 'region': region}
    if opening_mm is not None:
        g = opening_mm / 1000.0
        out['finger_pads'] = [{'center': (ref + R @ np.array([PAD_CENTER[0], s * (g / 2 + 0.003), 0])).tolist(),
                               'axes': R.tolist(), 'half_extents': [PAD_LEN / 2, 0.003, 0.0085]} for s in (-1, 1)]
        out['fingertip_points'] = [(ref + R @ np.array([FRONT_TIP[0], s * g / 2, 0])).tolist() for s in (-1, 1)]
    return out


# ----------------------------------------------------------------------------- finger geometry and clearance
def gripper_boxes(ref, R, gap_m):
    """Conservative OBBs (centre, R, half extents) for pads, distal fingers and the hand incl. wrist camera."""
    ref = np.asarray(ref, float)
    boxes = []
    for s in (-1, 1):
        boxes.append(('pad', ref + R @ np.array([PAD_CENTER[0], s * (gap_m / 2 + 0.003), 0]), R,
                      np.array([PAD_LEN / 2, 0.003, 0.0085])))
        boxes.append(('finger', ref + R @ np.array([-0.0237, s * (gap_m / 2 + 0.006), 0]), R,
                      np.array([0.0213, 0.006, 0.012])))
        # proximal finger links (URDF link7/8 spheres reach y = gap/2 + ~0.04, z down to -0.04 at x ~ -0.06)
        boxes.append(('finger_base', ref + R @ np.array([-0.062, s * (gap_m / 2 + 0.02), -0.01]), R,
                      np.array([0.022, 0.02, 0.025])))
    boxes.append(('hand', ref + R @ np.array([-0.1225, 0, 0]), R, np.array([0.0775, 0.04, 0.035])))
    # wrist camera on the tool x jaw side (URDF 'camera' spheres at x -0.073, z +0.054, r 0.017): the inter-arm 2 mm
    # check refused receivers at the donor camera that this model did not contain
    boxes.append(('camera', ref + R @ np.array([-0.073, 0, 0.054]), R, np.array([0.018, 0.046, 0.019])))
    return boxes


def box_points(boxes, n=5):
    """Grid points filling OBBs [(name, c, R, h), ...], to add an unseen body (the other gripper) as obstacle points."""
    grid = np.stack(np.meshgrid(*[np.linspace(-1, 1, n)] * 3, indexing='ij'), -1).reshape(-1, 3)
    return np.concatenate([c + (grid * h) @ Rb.T for _n, c, Rb, h in boxes]) if boxes else np.zeros((0, 3))


def between_fingers(points, ref, R, gap_m):
    """Points in the space between this gripper's fingers at its current pose (a held part, or what is about
    to be grasped). They move with the gripper (or are the grasp target), so they are not obstacles."""
    local = (np.asarray(points, float) - np.asarray(ref, float)) @ R
    return ((local[:, 0] > -0.03) & (local[:, 0] < 0.02) & (np.abs(local[:, 1]) < gap_m / 2 + 0.004)
            & (np.abs(local[:, 2]) < 0.03))


def points_to_box(points, c, R, h):
    """Signed distance from points to an OBB (negative inside)."""
    local = (points - c) @ R
    q = np.abs(local) - h
    outside = np.linalg.norm(np.maximum(q, 0), axis=1)
    inside = np.minimum(np.max(q, axis=1), 0)
    return outside + inside


def interpolate_targets(start, end, n):
    """Poses along a straight-line reference path with linearly blended axes (n+1 samples)."""
    (r0, R0), (r1, R1) = start, end
    out = []
    for t in np.linspace(0, 1, n + 1):
        out.append((r0 + t * (r1 - r0), frame((1 - t) * R0[:, 0] + t * R1[:, 0], (1 - t) * R0[:, 1] + t * R1[:, 1])))
    return out


def clearance(scene_points, poses, gap_m, held_box=None, exclude=(), exclude_points=None, exclude_radius=0.004):
    """Minimum distance (m) between gripper (+ held part box, given in the gripper frame) and scene points.

    poses: list of (ref, R). exclude: OBBs (c, R, h) whose points are ignored (the target part, the support).
    Returns dict with min_clearance_mm, which box, sample index, nearest point.
    """
    pts = np.asarray(scene_points, float)
    for c, Rb, h in exclude:
        pts = pts[points_to_box(pts, c, Rb, h) > 0]
    if exclude_points is not None and len(exclude_points) and len(pts):
        from scipy.spatial import cKDTree
        d, _ = cKDTree(np.asarray(exclude_points, float)).query(pts, k=1, distance_upper_bound=exclude_radius)
        pts = pts[~np.isfinite(d)]  # drop only the part's own surface, not what lies under or beside it
    if len(pts) and poses:  # ignore what the gripper already overlaps at the start (its own body, or contact)
        r0, R0 = poses[0]
        start = np.zeros(len(pts), bool)
        for _n, c, Rb, h in gripper_boxes(r0, R0, gap_m):
            start |= points_to_box(pts, c, Rb, h + 0.01) <= 0
        pts = pts[~start]
    best = {'min_clearance_mm': None, 'box': None, 'sample': None, 'point': None, 'n_points': int(len(pts))}
    if len(pts) == 0:
        return best
    for i, (ref, R) in enumerate(poses):
        boxes = gripper_boxes(ref, R, gap_m)
        if held_box is not None:
            c_l, R_l, h = held_box
            boxes.append(('held', ref + R @ c_l, R @ R_l, h))
        for name, c, Rb, h in boxes:
            near = pts[np.linalg.norm(pts - c, axis=1) < np.linalg.norm(h) + 0.05]
            if len(near) == 0:
                continue
            d = points_to_box(near, c, Rb, h)
            j = int(np.argmin(d))
            if best['min_clearance_mm'] is None or d[j] * 1000 < best['min_clearance_mm']:
                best.update(min_clearance_mm=float(d[j] * 1000), box=name, sample=i, point=near[j].tolist())
    return best


def part_box(part, margin=0.003):
    """OBB of a measured part (from center, axes, extents, support/top), for exclusion or as a held box."""
    if 'major' not in (part.get('extent_mm') or {}) or 'axes' not in part:  # a point feature: a small cube on it
        q = np.asarray(part.get('position') or part.get('top_point') or [*part['center_xy'], part['top_z']], float)
        return q, np.eye(3), np.full(3, 0.01 + margin)
    c_xy = np.asarray(part['center_xy'], float)
    major = np.r_[part['axes']['major'], 0.0]
    minor = np.r_[part['axes']['minor'], 0.0]
    top = part['top_z']
    bottom = part.get('support_z', part.get('visible_bottom_z', top - 0.02))
    c = np.r_[c_xy, (top + bottom) / 2]
    R = np.stack([major, minor, [0, 0, 1]], 1)
    h = np.array([part['extent_mm']['major'] / 2000 / 0.9 + margin, part['extent_mm']['minor'] / 2000 / 0.9 + margin,
                  (top - bottom) / 2 + margin])  # 5-95% extents -> full size approx /0.9
    return c, R, h


# ----------------------------------------------------------------------------- grasp candidates (6.2.1)
def grasp_candidates(part, scene_points=None, arm_state=None, own_points=None, approach=(0, 0, -1), margin_mm=12.0,
                     min_overlap_mm=6.0, support_clear_mm=3.0, clearance_margin_mm=3.0, pregrasp_m=0.06,
                     n_max=5):
    """Top-down parallel-jaw grasp candidates on a measured part (fixed-layer default method).

    Segments: the part's width profile along its major axis; for each slice the jaw closes across the minor
    axis (and across the major axis when the part is short enough). Hard conditions: opening within the
    gripper, pad overlap >= min(min_overlap, 0.6*local thickness), fingertips >= support + support_clear,
    finger clearance >= margin (None = not observable, kept but flagged). Score prefers the centroid,
    thicker segments, deeper overlap and small motion from the current pose.
    """
    out = {'candidates': [], 'rejected': [], 'needs_agent': [], 'unknowns': []}
    if not part or not part.get('valid'):
        out['needs_agent'].append('part not measured'); return out
    support = part.get('support_z')
    if support is None:
        out['needs_agent'].append('no support height (part not resting on a flat surface): grasp height unknown')
        return out
    thick = part.get('thickness_mm', 0) / 1000
    sig_t = (part.get('sigma') or {}).get('thickness_mm', 1.0) / 1000
    if thick < 0.003 and thick < 2 * max(sig_t, 0.001) + 0.001:
        out['needs_agent'].append(f'thin flat part ({thick * 1000:.1f} mm): parallel pinch from above is infeasible '
                                  'within measurement error; consider pushing it to an edge, tilting, or another strategy')
        return out
    c_xy = np.asarray(part['center_xy'], float)
    centroid = np.asarray(part.get('centroid_xy', c_xy), float)
    major = np.r_[part['axes']['major'], 0.0]
    minor = np.r_[part['axes']['minor'], 0.0]
    a = unit(approach)
    slices = list(part.get('width_profile') or [])
    slices.append({'at_mm': 0.0, 'width_mm': part['extent_mm']['minor'], 'top_z': part['top_z'], 'centre': True})
    cur = state_frame(arm_state) if arm_state else None
    thick_all = [s_['top_z'] - support for s_ in slices if s_['top_z'] - support > 0.002]
    min_thick = max(min(thick_all), 0.002) if thick_all else max(thick, 0.002)
    # A tall thin plate (an upright coin, a card in a holder) is neither a lying rod nor a sloped prism: its own
    # visible height is several times its width, the faces below the rounded top are flat and parallel.
    vis_h = part['extent_mm'].get('visible_height') or 0.0
    upright_plate = vis_h > 2.5 * part['extent_mm']['minor']
    sloped = (part.get('top_width_mm') is not None and part['top_width_mm'] < 0.5 * part['extent_mm']['minor']
              and not upright_plate)
    elongated = part['extent_mm']['minor'] < 0.4 * part['extent_mm']['major']
    for sl in slices:
        s = sl['at_mm'] / 1000
        pt_xy = c_xy + major[:2] * s
        local_top = sl['top_z']
        local_thick = local_top - support
        for jaw_name, jaw, width_mm in (('across_minor', minor, sl['width_mm']),
                                        ('across_major', major, part['extent_mm']['major'] / 0.9)):
            if jaw_name == 'across_major' and not sl.get('centre'):
                continue
            full_w = width_mm / 0.9  # 5-95% slice widths understate the part by ~10%; tops are narrower than bases
            opening = min(MAX_GAP_MM - 3, full_w + margin_mm)
            reasons = []
            if full_w + 4 > MAX_GAP_MM - 3:
                reasons.append(f'part width {full_w:.0f} mm leaves < 4 mm spare in the gripper ({MAX_GAP_MM - 3:.0f})')
            # As deep as the pad allows (sloped or rounded tops slip), but never deeper than the part's own thickness
            # below its local top: a segment much higher than the part is thick rests on something (a stand).
            eff_thick = min(local_thick, min_thick + 0.004)
            if part['extent_mm']['major'] > 4 * part['extent_mm']['minor'] and not upright_plate:  # a lying rod is about as thick as it is wide
                eff_thick = min(eff_thick, 1.3 * width_mm / 1000)
            want = min(PAD_LEN - 0.001, 0.8 * eff_thick)
            tip_z = max(support + support_clear_mm / 1000, local_top - want)
            overlap = local_top - tip_z
            need = min(min_overlap_mm / 1000, 0.6 * eff_thick)
            if overlap < need - 1e-4:
                reasons.append(f'pad overlap {overlap * 1000:.1f} mm < {need * 1000:.1f} mm')
            # pick the jaw sign closer to the current jaw (avoids a 180 deg roll)
            jaw_v = jaw.copy()
            if cur is not None and jaw_v @ cur[1][:, 1] < 0:
                jaw_v = -jaw_v
            R = frame(a, jaw_v)
            ref = np.r_[pt_xy, tip_z] - R @ FRONT_TIP
            cand = {'segment': 'centre' if sl.get('centre') else f"{sl['at_mm']:+.0f} mm", 'jaw': jaw_name,
                    'opening_mm': round(opening, 1), 'held_width_mm': round(full_w, 1),
                    'ee_target': target_dict(ref, R), 'pregrasp': target_dict(ref - a * pregrasp_m, R),
                    'predicted': {'fingertip_z': tip_z, 'pad_overlap_mm': overlap * 1000,
                                  'local_thickness_mm': local_thick * 1000, 'support_z': support}}
            if scene_points is not None and len(scene_points):
                sup_box = (np.r_[pt_xy, support - 0.01], np.eye(3), np.array([0.3, 0.3, 0.0105]))
                own = own_points
                excl = [sup_box] if own is not None else [part_box(part), sup_box]
                cl = clearance(scene_points, interpolate_targets((ref - a * pregrasp_m, R), (ref, R), 6),
                               opening / 1000, exclude=excl, exclude_points=own)
                cand['predicted']['min_clearance_mm'] = cl['min_clearance_mm']
                cand['predicted']['clearance_box'] = cl['box']
                if cl['min_clearance_mm'] is None:
                    out['unknowns'].append(f"{cand['segment']}: clearance not observable")
                elif cl['min_clearance_mm'] < clearance_margin_mm:
                    reasons.append(f"{cl['box']} clearance {cl['min_clearance_mm']:.1f} mm < {clearance_margin_mm} mm")
            if reasons:
                cand['rejected_because'] = reasons
                out['rejected'].append(cand)
                continue
            d_cent = np.linalg.norm(pt_xy - centroid) * 1000
            motion = 0.0
            if cur is not None:
                motion = np.linalg.norm(ref - cur[0]) * 1000 / 10 + rotation_deg(cur[1], R) / 10
            slope_pen = 25.0 if (sloped and jaw_name == 'across_minor') else 0.0  # pads on sloped faces squeeze it out
            elev_pen = 10.0 if local_thick > min_thick + 0.008 else 0.0     # prefer segments resting on the support
            end_pen = 15.0 if (elongated and jaw_name == 'across_major') else 0.0  # end-to-end squeeze pivots about the jaw
            cand['score'] = round(-d_cent + 0.5 * eff_thick * 1000 + 0.5 * overlap * 1000 - motion - slope_pen - elev_pen
                                  - end_pen, 2)
            if slope_pen or elev_pen or end_pen:
                cand['predicted']['penalties'] = {'sloped_sides': slope_pen, 'elevated_segment': elev_pen,
                                                  'end_to_end': end_pen}
            cand['rationale'] = (f"{cand['segment']} segment, jaw {jaw_name}, {d_cent:.0f} mm from centroid, "
                                 f"local thickness {local_thick * 1000:.1f} mm, pad overlap {overlap * 1000:.1f} mm, "
                                 f"opening {opening:.0f} mm")
            out['candidates'].append(cand)
    out['candidates'].sort(key=lambda c: -c['score'])
    out['candidates'] = out['candidates'][:n_max]
    if not out['candidates']:
        out['needs_agent'].append('no grasp candidate passed the checks; see rejected reasons')
    return out


PAD_HALF_HEIGHT = 0.0085  # pad half extent along z (= tool x jaw), see gripper_boxes


def side_grasp_candidates(part, scene_points=None, arm_state=None, own_points=None, margin_mm=12.0, min_overlap_mm=6.0,
                          support_clear_mm=3.0, clearance_margin_mm=3.0, pregrasp_m=0.06, height_frac=0.5, n_max=5,
                          arm_base=None):
    """Horizontal (side) two-face grasps: the tool approaches horizontally along a principal axis and the jaw closes
    across the other one (e.g. a cup body, a tall block). Grasp height = support + height_frac * thickness, kept so the
    pads stay above the support (+ support_clear) and below the top. Same hard conditions as grasp_candidates."""
    out = {'candidates': [], 'rejected': [], 'needs_agent': [], 'unknowns': []}
    if not part or not part.get('valid'):
        out['needs_agent'].append('part not measured'); return out
    support, top = part.get('support_z'), part['top_z']
    if support is None:
        out['needs_agent'].append('no support height: side grasp height unknown'); return out
    c_xy = np.asarray(part['center_xy'], float)
    axes = {'major': np.r_[part['axes']['major'], 0.0], 'minor': np.r_[part['axes']['minor'], 0.0]}
    ext = {'major': part['extent_mm']['major'] / 900.0, 'minor': part['extent_mm']['minor'] / 900.0}  # 5-95% -> full, m
    lo = support + support_clear_mm / 1000 + PAD_HALF_HEIGHT
    hi = top - PAD_HALF_HEIGHT
    if hi < lo:
        out['needs_agent'].append(f'part {1000 * (top - support):.0f} mm tall: too low for a side grasp '
                                  f'(pads need {1000 * (2 * PAD_HALF_HEIGHT) + support_clear_mm:.0f} mm)'); return out
    z = float(np.clip(support + height_frac * (top - support), lo, hi))
    cur = state_frame(arm_state) if arm_state else None
    base = np.asarray(arm_base, float) if arm_base is not None else (cur[0] if cur else None)
    for along, across in (('major', 'minor'), ('minor', 'major')):
        for s in (1, -1):
            d = s * axes[along]                       # approach direction (tool axis), horizontal
            jaw = np.cross([0, 0, 1.0], d)
            width = ext[across]
            opening = min(MAX_GAP_MM - 3, width * 1000 + margin_mm)
            reasons = []
            if width * 1000 + 4 > MAX_GAP_MM - 3:
                reasons.append(f'width {width * 1000:.0f} mm across the jaw leaves < 4 mm spare in the gripper')
            depth = ext[along]
            overlap = min(PAD_LEN - 0.001, 0.6 * depth)
            if overlap * 1000 < min(min_overlap_mm, 0.6 * depth * 1000) - 0.1:
                reasons.append(f'pad overlap {overlap * 1000:.1f} mm too small')
            near_face = np.r_[c_xy - d[:2] * depth / 2, z]
            tip = near_face + d * overlap
            R = frame(d, jaw if (cur is None or jaw @ cur[1][:, 1] >= 0) else -jaw)
            ref = tip - R @ FRONT_TIP
            cand = {'segment': f'side {along} {"+" if s > 0 else "-"}', 'jaw': f'across_{across}', 'approach': 'side',
                    'opening_mm': round(opening, 1), 'held_width_mm': round(width * 1000, 1),
                    'ee_target': target_dict(ref, R), 'pregrasp': target_dict(ref - d * pregrasp_m, R),
                    'predicted': {'grasp_height_z': z, 'pad_overlap_mm': overlap * 1000, 'support_z': support}}
            if scene_points is not None and len(scene_points):
                sup_box = (np.r_[c_xy, support - 0.01], np.eye(3), np.array([0.3, 0.3, 0.0105]))
                cl = clearance(scene_points, interpolate_targets((ref - d * pregrasp_m, R), (ref, R), 8), opening / 1000,
                               exclude=[sup_box] if own_points is not None else [part_box(part), sup_box],
                               exclude_points=own_points)
                cand['predicted']['min_clearance_mm'] = cl['min_clearance_mm']
                cand['predicted']['clearance_box'] = cl['box']
                if cl['min_clearance_mm'] is None:
                    out['unknowns'].append(f"{cand['segment']}: clearance not observable")
                elif cl['min_clearance_mm'] < clearance_margin_mm:
                    reasons.append(f"{cl['box']} clearance {cl['min_clearance_mm']:.1f} mm < {clearance_margin_mm} mm")
            if reasons:
                cand['rejected_because'] = reasons
                out['rejected'].append(cand)
                continue
            # prefer approaching from the arm's own side (the far side needs the arm to reach around the part)
            from_arm = float(d[:2] @ unit(c_xy - base[:2])) if base is not None else 0.0
            motion = (np.linalg.norm(ref - cur[0]) * 1000 / 10 + rotation_deg(cur[1], R) / 10) if cur else 0.0
            cand['score'] = round(10 * from_arm + 0.5 * overlap * 1000 - motion, 2)
            cand['rationale'] = (f"side approach along {along} ({'+' if s > 0 else '-'}), jaw across {across} "
                                 f"{width * 1000:.0f} mm, at z {z:.3f} ({height_frac:.0%} of height), overlap {overlap * 1000:.1f} mm")
            out['candidates'].append(cand)
    out['candidates'].sort(key=lambda c: -c['score'])
    out['candidates'] = out['candidates'][:n_max]
    if not out['candidates']:
        out['needs_agent'].append('no side grasp passed the checks; see rejected reasons')
    return out


# ----------------------------------------------------------------------------- held part
def part_reference_points(part):
    """Centre (3D) and major axis (3D) of a measured part."""
    # The top point is measurable both on a support and in the air (the centre height needs a support), so it
    # is the consistent reference for the held relation.
    return np.r_[part['center_xy'], part['top_z']], np.r_[part['axes']['major'], 0.0], part['top_z']


def measure_held(arm_state, part):
    """Part pose relative to the gripper: offset of its centre and its major axis in the gripper frame."""
    g, R = state_frame(arm_state)
    c, axis, top = part_reference_points(part)
    return {'offset_local': (R.T @ (c - g)).tolist(), 'axis_local': (R.T @ axis).tolist(),
            'top_local_z': float((R.T @ (np.r_[c[:2], top] - g))[2]), 'gripper_point': g.tolist()}


def verify_hold(arm_state, part, reference, max_shift_mm=3.0, max_tilt_deg=5.0):
    """Compare the current held relation with a reference (at grasp or last verified). held: True/False/None."""
    if not part or not part.get('valid'):
        return {'held': None, 'unknowns': ['slip_unverified: part not measured in this frame']}
    now = measure_held(arm_state, part)
    moved = float(np.linalg.norm(np.subtract(now['gripper_point'], reference.get('gripper_point', now['gripper_point']))) * 1000)
    if moved < 5.0:
        return {'held': None, 'gripper_motion_mm': moved, 'now': now,
                'unknowns': ['hold not tested: the gripper has not moved since the reference (lift first)']}
    shift = float(np.linalg.norm(np.subtract(now['offset_local'], reference['offset_local'])) * 1000)
    a, b = unit(now['axis_local']), unit(reference['axis_local'])
    tilt = float(np.degrees(np.arccos(np.clip(abs(a @ b), -1, 1))))
    return {'held': bool(shift <= max_shift_mm and tilt <= max_tilt_deg), 'shift_mm': shift, 'tilt_deg': tilt,
            'gripper_motion_mm': moved,
            'now': now, 'limits': {'max_shift_mm': max_shift_mm, 'max_tilt_deg': max_tilt_deg}}


def lift_group(arm, arm_state, lift_mm=15.0, speed_mps=0.05, other_gripper='keep'):
    """Small slow vertical lift with a checkpoint, to verify the grasp before a long move."""
    g, R = state_frame(arm_state)
    t = target_dict(g + np.array([0, 0, lift_mm / 1000]), R)
    other = 'right' if arm == 'left' else 'left'
    return {'active_arms': arm, arm: t, other: None,
            'grippers': {arm: {'command': 'keep', 'when': 'before', 'width_mm': None},
                         other: {'command': other_gripper, 'when': 'before', 'width_mm': None}},
            'duration_s': round(max(0.4, lift_mm / 1000 / speed_mps), 2), 'checkpoint': True,
            'expectation': (f'The {arm} gripper rises {lift_mm:.0f} mm and the held part rises with it, staying between '
                            'the fingers without visible tilt or sliding; nothing else moves.')}


# ----------------------------------------------------------------------------- relations
def point_offset(work_point, target_point, target_axis=(0, 0, 1)):
    d = np.asarray(work_point, float) - np.asarray(target_point, float)
    ax = unit(target_axis)
    axial = float(d @ ax)
    lat = d - axial * ax
    return {'axial_mm': axial * 1000, 'lateral_mm': float(np.linalg.norm(lat) * 1000), 'lateral_vec_m': lat.tolist()}


def axis_angle(a, b, symmetric=True):
    c = float(unit(a) @ unit(b))
    if symmetric:
        c = abs(c)
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def containment(point, center, radius_m, axis=(0, 0, 1)):
    off = point_offset(point, center, axis)
    return dict(off, inside=off['lateral_mm'] <= radius_m * 1000, margin_mm=radius_m * 1000 - off['lateral_mm'])


def height_above(point, plane_z):
    return {'height_mm': (float(np.asarray(point)[2]) - plane_z) * 1000}


def pair_alignment(work_pts, target_pts):
    w, t = np.asarray(work_pts, float), np.asarray(target_pts, float)
    wm, tm = w.mean(0), t.mean(0)
    wd, td = w[1] - w[0], t[1] - t[0]
    yaw = float(np.degrees(np.arctan2(wd[1], wd[0]) - np.arctan2(td[1], td[0])))
    yaw = (yaw + 90) % 180 - 90
    return {'lateral_mm': float(np.linalg.norm((wm - tm)[:2]) * 1000), 'vertical_mm': float((wm - tm)[2] * 1000),
            'yaw_deg': yaw, 'spacing_diff_mm': float((np.linalg.norm(wd) - np.linalg.norm(td)) * 1000)}


# ----------------------------------------------------------------------------- work end -> gripper target
def work_pose_to_ee(arm_state, held, work_point_local, target_point, target_axis=None, work_axis_local=None,
                    spin_axis_local=None, spin_deg=0.0, spin_toward=None):
    """Gripper target that brings a held part's working point to target_point (and its axis onto target_axis).

    held: measure_held() result (gripper-frame relation); work_point_local: the working point in the gripper
    frame (e.g. held['offset_local'] plus a feature offset); the rotation is the smallest one from the current
    gripper orientation that aligns the part axis with target_axis.

    spin_axis_local / spin_deg: an extra rotation about a gripper-frame axis through the working point, applied
    after the alignment. Use it when the task leaves that rotation free and the plain pose is out of reach: a flat
    part pinched across its faces (coin, card) turns in its own plane when spun about the jaw axis [0, 1, 0], so it
    stays aligned with a slot while the hand leans toward the far side (e.g. 45-80 deg). For a disc, spin about its
    centre (work point = centre; target = slot point + radius up). spin_toward: world direction the tool axis
    should lean toward (picks the sign).
    """
    g, R = state_frame(arm_state)
    R_new = R
    if target_axis is not None:
        axis_world = R @ unit(work_axis_local if work_axis_local is not None else held['axis_local'])
        tgt = unit(target_axis)
        if axis_world @ tgt < 0 and work_axis_local is None:  # part axis is unsigned unless given explicitly
            tgt = -tgt
        R_new = align_rotation(axis_world, tgt) @ R
    if spin_axis_local is not None and spin_deg:
        k = unit(R_new @ np.asarray(spin_axis_local, float))
        Rp, Rm = rodrigues(k, np.radians(spin_deg)) @ R_new, rodrigues(k, -np.radians(spin_deg)) @ R_new
        if spin_toward is not None and (Rm[:, 0] @ np.asarray(spin_toward, float)) > (Rp[:, 0] @ np.asarray(spin_toward, float)):
            Rp = Rm
        R_new = Rp
    ref = np.asarray(target_point, float) - R_new @ np.asarray(work_point_local, float)
    return target_dict(ref, R_new), {'rotation_deg': rotation_deg(R, R_new), 'translation_mm': float(np.linalg.norm(ref - g) * 1000)}


# ----------------------------------------------------------------------------- stage methods
def align_above(arm_state, held, work_point_local, target_point, target_axis=(0, 0, 1), standoff_mm=25.0,
                work_axis_local=None):
    goal = np.asarray(target_point, float) + unit(target_axis) * standoff_mm / 1000
    t, info = work_pose_to_ee(arm_state, held, work_point_local, goal, target_axis, work_axis_local)
    return {'ee_target': t, 'predicted': dict(info, work_point=goal.tolist()),
            'rationale': f'working point {standoff_mm:.0f} mm above the target along its axis, axes aligned'}


def guarded_insert_step(arm_state, work_point_world, target_point, target_axis=(0, 0, 1), step_mm=8.0,
                        lateral_tol_mm=2.0, stop_margin_mm=2.0, depth_mm=0.0):
    """One bounded step: correct lateral error first; otherwise advance along -axis, never past depth_mm."""
    g, R = state_frame(arm_state)
    rel = point_offset(work_point_world, target_point, target_axis)
    ax = unit(target_axis)
    if rel['lateral_mm'] > lateral_tol_mm:
        move = -np.asarray(rel['lateral_vec_m'])
        why = f"lateral {rel['lateral_mm']:.1f} mm > tol {lateral_tol_mm} mm: correct before advancing"
    else:
        adv = min(step_mm, max(0.0, rel['axial_mm'] + depth_mm - stop_margin_mm)) / 1000
        move = -ax * adv
        why = f"lateral {rel['lateral_mm']:.1f} mm within tol: advance {adv * 1000:.1f} mm"
    return {'ee_target': target_dict(g + move, R), 'relation': rel, 'rationale': why}


def place_on_support(arm_state, held_bottom_world, support_point, clearance_mm=3.0):
    g, R = state_frame(arm_state)
    goal = np.asarray(support_point, float) + [0, 0, clearance_mm / 1000]
    return {'ee_target': target_dict(g + goal - np.asarray(held_bottom_world, float), R),
            'rationale': f'bottom {clearance_mm:.0f} mm above the support point, orientation kept'}


def rotate_about_axis(arm_state, axis_point, axis_dir, angle_deg):
    g, R = state_frame(arm_state)
    Q = rodrigues(axis_dir, np.radians(angle_deg))
    p = np.asarray(axis_point, float)
    return {'ee_target': target_dict(p + Q @ (g - p), Q @ R), 'rationale': f'rotate {angle_deg:+.0f} deg about the axis'}
