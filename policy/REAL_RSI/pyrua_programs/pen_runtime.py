"""Bind RGB-calibrated camera views for both localization and pixel projection."""
from contextlib import ExitStack, contextmanager
from functools import partial
import json
import threading
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .episode_table import episode_table
from ..model import pose_matrix


_PEN_LOCK = threading.Lock()


@contextmanager
def calibration(state, out):
    from pyrualean.hosts import robodojo_sight as sight, robodojo_kinematics as kin

    folder = Path(__file__).resolve().parent
    fit = json.loads((folder / 'pen_calibration.json').read_text())
    camera = fit['cameras']
    head = camera['cam_head']
    # PyRUA's wrist_view accepts a pose without a camera name. Both arms use
    # the same mount; use the independently calibrated left wrist for both.
    wrist = camera['cam_left_wrist']

    def wrist_view(pose):
        return sight.View(wrist['K'], pose_matrix(pose) @ wrist['mount'])

    from pyrualean.hosts import robodojo_native as native, robodojo_tools as tools
    from pyrualean import robodojo

    jaw = fit['jaw']
    chain = fit['arm']
    origins = [kin._homogeneous(np.eye(3), p) for p in chain['origins']]
    axes = [np.array(v) for v in chain['axes']]
    with _PEN_LOCK, ExitStack() as stack:
        stack.enter_context(patch.object(native, 'segment', astra_fallback(native.segment, out)))
        stack.enter_context(patch.object(tools, 'GRIP_ZERO_M', fit['grip']['zero']))
        stack.enter_context(patch.object(tools, 'GRIP_SPAN_M', fit['grip']['span']))
        stack.enter_context(patch.object(robodojo, 'TCP_OFFSET', jaw['tcp']))
        stack.enter_context(patch.object(kin, 'TCP_OFFSET', jaw['tcp']))
        stack.enter_context(patch.object(kin, 'TIP_OFFSET', jaw['tip_measured']))
        for name in ('tcp', 'best_solution', 'line_path'):
            stack.enter_context(patch.object(kin, name, partial(getattr(kin, name), offset=jaw['tcp'])))
        clearance = kin.clearance_violations
        def measured_clearance(arm, q, offset=jaw['tcp']):
            return clearance(arm, q, offset)
        stack.enter_context(patch.object(kin, 'clearance_violations', measured_clearance))
        stack.enter_context(patch.object(kin, '_ORIGINS', origins))
        stack.enter_context(patch.object(kin, '_AXES', axes))
        stack.enter_context(episode_table(state, fit['table'], 'pen_calibration.json', out))
        stack.enter_context(patch.object(sight, 'head_view', lambda: sight.View(head['K'], head['T'])))
        stack.enter_context(patch.object(sight, 'wrist_view', wrist_view))
        # Use the observed segmentations directly. The host's occlusion mask
        # is generated from simulator measurements of the gripper and links.
        stack.enter_context(patch.object(sight, 'robot_pixels', lambda view, *a, **kw: np.zeros(view.shape, bool)))
        yield
from functools import lru_cache
from .pen_observation import public_obs

@lru_cache(maxsize=1)
def camera_rig():
    return json.loads(Path(__file__).with_name('pen_calibration.json').read_text())['cameras']

def calibrated_obs(raw):
    obs = public_obs(raw)
    rig = camera_rig()
    for name, cam in obs['vision'].items():
        cal = rig[name]
        pose = cal.get('T')
        if pose is None:
            arm = name.split('_')[1]
            pose = (pose_matrix(obs['state'][arm + '_ee_pose']) @ cal['mount']).tolist()
        cam.update(intrinsic_matrix=cal['K'], extrinsic_matrix=pose)
    return obs

def astra_fallback(original, out):
    from pyrualean.hosts import robodojo_tools as tools
    from .pen_astra import opening_center, fallen_endpoints, paired_shaft
    used = set()
    recovery = {}
    def segment(primitives, text_prompt, camera='cam_head', min_score=0.2):
        if text_prompt.startswith('pen holder paired shaft '):
            index,x,y=map(int,text_prompt.split()[-3:])
            if 'shaft' not in recovery:
                vision=tools._obs(primitives)['vision']
                recovery['shaft']=paired_shaft(vision['cam_head']['color'],vision['cam_left_wrist']['color'],(x,y),out)
            pts=recovery['shaft']
            point=pts[index] if pts is not None and 0<=index<4 else None
            return dict(found=point is not None,camera=camera,text_prompt=text_prompt,
                        centroid_rc=point[::-1] if point else None,score=1 if point else 0)
        if text_prompt in ('pen holder tabletop endpoint 0','pen holder tabletop endpoint 1'):
            if 'points' not in recovery:
                recovery['points'] = fallen_endpoints(tools._obs(primitives)['vision'][camera]['color'], out)
            points = recovery['points']
            point = points[int(text_prompt[-1])] if points is not None else None
            return dict(found=point is not None,camera=camera,text_prompt=text_prompt,
                        centroid_rc=point[::-1] if point else None,score=1 if point else 0)
        gap = text_prompt.startswith('pen holder free opening RGB at ')
        if not gap and text_prompt != 'pen holder opening midpoint: RGB landmark':
            return original(primitives, text_prompt, camera, min_score)
        key = 'gap' if gap else 'mouth'
        point = None
        if key not in used:
            used.add(key)
            center = tuple(map(int,text_prompt.split()[-2:])) if gap else None
            point = opening_center(tools._obs(primitives)['vision'][camera]['color'], out, center)
        return dict(found=point is not None, camera=camera, text_prompt=text_prompt,
                    centroid_rc=point[::-1] if point else None, score=1 if point else 0)
    return segment
