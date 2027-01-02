"""Acquire calibrated views of the headphone support before manipulating the scene."""
import math

import numpy as np
from scipy.optimize import least_squares

from coap.kinematics import JOINT_LOWER, JOINT_UPPER
from coap.tasks.headphone_stand_rgb import aim_point, capture_view, estimate_stand


def _unit(v):
    return v / max(float(np.linalg.norm(v)), 1.e-9)


def _geometry(ctx, camera, state):
    return ctx.perception.camera_geometry(camera, state, ctx.vision[camera]['color'].shape[:2])


def _look_plan(ctx, arm, target, previous):
    """Find a short wrist movement that frames the observed target with a new baseline."""
    kin = ctx.kinematics
    camera = 'cam_' + arm + '_wrist'
    other = 'right' if arm == 'left' else 'left'
    start = np.asarray(ctx.state[arm+'_arm_joint_state'], float)
    other_q = np.asarray(ctx.state[other+'_arm_joint_state'], float)
    origin, _, _, _ = _geometry(ctx, camera, ctx.state)
    head, _, _, _ = _geometry(ctx, 'cam_head', ctx.state)
    direction = _unit((origin-target)[:2])
    lateral = np.array([-direction[1], direction[0]])
    # Keep the camera on the approaching side of the object, above its support.
    side = np.r_[direction*.29, .12]
    offset = np.r_[lateral*.12, 0.]
    candidate_origins = (target + side + offset, target + side - offset)
    reference = [_unit(head-target)] + [_unit(p-target) for p in previous]

    def predict(q):
        pose = kin.forward(arm, q)
        origin, rotation, _, _ = _geometry(ctx, camera, {arm+'_ee_pose': pose})
        return origin, -rotation[:, 2]

    def safe(q):
        gaps0 = kin.public_clearance(arm, start, ctx.table_z, other, other_q)
        for j in np.linspace(start, q, 9):
            tcp = kin.forward(arm, j, tcp=True)[:3]
            if np.linalg.norm(tcp-target) < .12:
                return False
            gaps = kin.public_clearance(arm, j, ctx.table_z, other, other_q)
            if any(gaps[k] < min(0., gaps0[k]) - .001 for k in gaps):
                return False
        return True

    best = None
    lower = np.maximum(start - 1.35, JOINT_LOWER)
    upper = np.minimum(start + 1.35, JOINT_UPPER)
    if np.any(start < lower) or np.any(start > upper):
        return None
    for desired in candidate_origins:
        def residual(delta):
            eye, axis = predict(start + delta)
            return np.r_[axis - _unit(target-eye), 2.5*(eye-desired), .05*delta]
        q = start + least_squares(residual, np.zeros_like(start), bounds=(lower-start, upper-start), max_nfev=35).x
        eye, axis = predict(q)
        sight = _unit(target-eye)
        align = float(np.dot(sight, axis))
        parallax = min(float(np.linalg.norm(np.cross(-sight, old))) for old in reference)
        if align < math.cos(math.radians(16.)) or parallax < .12 or not safe(q):
            continue
        travel = float(np.max(np.abs(q-start)))
        if travel < .04:
            continue
        score = align + .55*parallax - .12*travel
        if best is None or score > best[0]:
            best = (score, arm, q, eye)
    return best


def locate_headphone_stand(ctx, segment, joint_move):
    """Capture synchronized frames at rest, and point a wrist at the head RGB detection if needed."""
    record = ctx.memory['stand_survey'] = {'start_step': int(ctx.steps), 'captures': [], 'moves': []}
    views = []

    def capture(camera):
        if camera not in ctx.vision:
            return None
        masks = segment(ctx, 'headphone stand', camera=camera)
        view = capture_view(ctx, camera, masks)
        record['captures'].append(dict(camera=camera, step=int(ctx.steps), proposals=len(masks),
                                       camera_xyz=None if view is None else np.asarray(view.origin).tolist()))
        if view is not None:
            views.append(view)
        return view

    head = capture('cam_head')
    for arm in ('left', 'right'):
        capture('cam_'+arm+'_wrist')
    pose = estimate_stand(views) if head is not None else None
    target = aim_point(head, ctx.table_z) if head is not None and pose is None else None
    if target is not None and ctx.kinematics is not None:
        target = np.asarray(target, float)
        record['aim_point'] = target.tolist()
        starts = {arm: np.asarray(ctx.state[arm+'_arm_joint_state'], float).copy()
                  for arm in ('left', 'right') if 'cam_'+arm+'_wrist' in ctx.vision}
        acquired = []
        for _ in range(2):
            plans = [_look_plan(ctx, arm, target, acquired) for arm in starts]
            plan = max((p for p in plans if p is not None), key=lambda p:p[0], default=None)
            if plan is None:
                break
            _, arm, goal, planned_eye = plan
            camera = 'cam_'+arm+'_wrist'
            begin = int(ctx.steps)
            try:
                ctx.stage = 'headset_stand_look'
                yield from joint_move(ctx, arm, goal, None, 9)
                yield from ctx.hold(2)
                eye, rot, _, _ = _geometry(ctx, camera, ctx.state)
                acquired.append(np.asarray(eye).copy())
                direction = _unit(target-eye)
                visible = float(-rot[:,2] @ direction)
                record['moves'].append(dict(arm=arm, begin=begin, end=int(ctx.steps),
                                           target_in_view_cos=visible,
                                           camera_position_error=float(np.linalg.norm(eye-planned_eye))))
                capture(camera)
                pose = estimate_stand(views)
            finally:
                ctx.stage = 'headset_stand_return'
                yield from joint_move(ctx, arm, starts[arm], None, 9)
                yield from ctx.hold(2)
            if pose is not None:
                break
    record['end_step'] = int(ctx.steps)
    ctx.memory['stand_measure'] = dict(pose, status='measured') if pose is not None else dict(status='unresolved')
    return pose
