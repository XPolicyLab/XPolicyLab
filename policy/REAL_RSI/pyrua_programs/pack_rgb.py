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


_PACK_LOCK = threading.Lock()


@contextmanager
def pack_calibration(state, out):
    from pyrualean.hosts import robodojo_sight as sight, robodojo_kinematics as kin

    folder = Path(__file__).resolve().parent
    fit = json.loads((folder / 'pack_geometry.json').read_text())
    camera = json.loads((folder / 'laptop_rgb_calibration.json').read_text())['cameras']
    head = camera['cam_head']
    # PyRUA's wrist_view accepts a pose without a camera name. Both arms use
    # the same mount; use the independently calibrated left wrist for both.
    wrist = camera['cam_left_wrist']

    def wrist_view(pose):
        return sight.View(wrist['K'], pose_matrix(pose) @ wrist['mount'])

    from pyrualean.hosts import robodojo_native as native
    from pyrualean import robodojo

    jaw = json.loads((folder / 'pack_jaw.json').read_text())
    chain = json.loads((folder / 'pack_arm.json').read_text())
    origins = [kin._homogeneous(np.eye(3), p) for p in chain['origins']]
    axes = [np.array(v) for v in chain['axes']]
    with _PACK_LOCK, ExitStack() as stack:
        stack.enter_context(patch.object(native, 'segment', landmark_tool(native.segment, out)))
        stack.enter_context(patch.object(robodojo, 'TCP_OFFSET', jaw['tcp']))
        stack.enter_context(patch.object(kin, 'TIP_OFFSET', jaw['outer']))
        for name in ('tcp', 'best_solution', 'line_path'):
            stack.enter_context(patch.object(kin, name, partial(getattr(kin, name), offset=jaw['tcp'])))
        # Public wrist RGB showed a shoe leaving the jaw on a 24 cm carry,
        # before it reached the rim. Use smaller steps only on long loaded moves.
        from pyrualean.hosts import robodojo_tools as tools
        move_pose = tools.move_pose
        def loaded_move(primitives, start, xyz, arm='right', gripper=0, **kwargs):
            if gripper == 1:
                public = tools._obs(primitives)['state']
                opening = tools._opening(public,arm)
                current = kin.tcp(kin.fk(arm,tools._joints(public,arm)))
                travel=np.linalg.norm(current-np.asarray(xyz))
                rise=np.asarray(xyz)-current
                if .35<opening<.80 and current[2]<fit['table']+.06 and rise[2]>.04 and np.linalg.norm(rise[:2])<.018:
                    # A tall shoe can close firmly, then leave the jaw on
                    # the first fast lift. Slow only the loaded vertical lift.
                    with patch.object(kin,'line_path',partial(kin.line_path,step_m=.007)), patch.object(tools,'JOINT_STEP_RAD',.08):
                        return move_pose(primitives,start,xyz=xyz,arm=arm,gripper=gripper,**kwargs)
                if .035 < opening < .23 and current[2] < fit['table']+.105 and travel > .035:
                    with patch.object(kin,'line_path',partial(kin.line_path,step_m=.007)), patch.object(tools,'JOINT_STEP_RAD',.08):
                        return move_pose(primitives,start,xyz=xyz,arm=arm,gripper=gripper,**kwargs)
                if .035 < opening < .85 and np.linalg.norm(current-np.asarray(xyz)) < .014 and kwargs.get('yaw') is not None:
                    q = tools._joints(public,arm)
                    target, _ = tools._target(arm,q,xyz,kwargs.get('pitch'),kwargs['yaw'],kwargs.get('roll'))
                    if kin.rotation_error(kin.fk(arm,q)[:3,:3],target[:3,:3]) > 12:
                        with patch.object(kin,'line_path',partial(kin.line_path,step_deg=3.0)), patch.object(tools,'JOINT_STEP_RAD',.065):
                            return move_pose(primitives,start,xyz=xyz,arm=arm,gripper=gripper,**kwargs)
                if .035 < opening < .85 and np.linalg.norm(current[:2]-np.asarray(xyz)[:2]) > .15:
                    with patch.object(kin,'line_path',partial(kin.line_path,step_m=.011)), patch.object(tools,'JOINT_STEP_RAD',.105):
                        return move_pose(primitives,start,xyz=xyz,arm=arm,gripper=gripper,**kwargs)
            return move_pose(primitives,start,xyz=xyz,arm=arm,gripper=gripper,**kwargs)
        stack.enter_context(patch.object(tools,'move_pose',loaded_move))
        clearance = kin.clearance_violations
        def measured_clearance(arm, q, offset=jaw['tcp']):
            return clearance(arm, q, offset)
        stack.enter_context(patch.object(kin, 'clearance_violations', measured_clearance))
        stack.enter_context(patch.object(kin, '_ORIGINS', origins))
        stack.enter_context(patch.object(kin, '_AXES', axes))
        bases = stack.enter_context(episode_table(state, fit['table'], 'pack_geometry.json / laptop_rgb_calibration.json', out))
        stack.enter_context(patch.object(sight, 'head_view', lambda: sight.View(head['K'], head['T'])))
        stack.enter_context(patch.object(sight, 'wrist_view', wrist_view))
        # Use the observed segmentations directly. The host's occlusion mask
        # is generated from simulator measurements of the gripper and links.
        stack.enter_context(patch.object(sight, 'robot_pixels', lambda view, *a, **kw: np.zeros(view.shape, bool)))
        # The two arm links and shoulder offset bound the horizontal reach
        # of the wrist. The real IK and collision checks still decide the move.
        shoulder_span = sum(np.linalg.norm(v) for v in chain['origins'][1:4])
        yield dict(fit, shoulder_span=shoulder_span, cameras=camera, tcp=jaw['tcp'], tip_extension=jaw['outer'] - jaw['tcp']), {arm: (np.asarray(m) @ origins[0])[:2, 3].tolist() for arm, m in bases.items()}


RIM_PROMPT = ('In this {width} by {height} head camera RGB, find the open cardboard box. '
              'Mark the two ends of the TOP edge of the long wall closest to the camera. '
              'This edge separates the interior floor from the outside front face. '
              'Exclude flaps, their tips, shadows, and the feet of the wall. '
              'Return exactly [[left_col,left_row],[right_col,right_row]] in original '
              'pixels or null if the rim is obscured. Use no tools.')


def rim_hint(frame, out):
    """Ask for two observed endpoints only when cardboard color is unreliable."""
    import cv2
    from XPolicyLab.utils.process_data import decode_image_bit
    from .swap_astra import image_points

    rgb = decode_image_bit(frame)
    r, g, b = np.moveaxis(np.asarray(rgb, dtype=np.int32), -1, 0)
    mask = (r > 80) & (g*100 > 66*r) & (g-b > 25) & (r-g < 70) & (r-g > 5)
    mask = cv2.morphologyEx(mask.astype('uint8'), cv2.MORPH_OPEN, np.ones((3, 3), 'uint8'))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    if np.any((areas >= 7000) & (areas <= 26000)):
        return None
    return image_points(frame, out, RIM_PROMPT, 'astra_pack_rim.json')


def landmark_tool(original, out):
    from pyrualean.hosts import robodojo_tools as tools
    from .swap_astra import image_points
    used = set()
    queried_fronts = set()
    orientation_items = {'shoe': ('toe', 'heel'), 'hammer': ('head', 'handle end'),
                         'toothbrush': ('bristles', 'handle end')}

    def segment(primitives, text_prompt, camera='cam_head', min_score=0.2):
        item = text_prompt.removeprefix('pack: uncertain front ')
        fallback = item in orientation_items and item != text_prompt
        if not fallback and text_prompt not in ('pack: identify car nose', 'pack: initial rim', 'pack: remeasure shifted rim'):
            return original(primitives, text_prompt, camera, min_score)
        missing = dict(found=False, camera=camera, text_prompt=text_prompt)
        key = 'one uncertain front' if fallback else text_prompt
        if fallback and item in queried_fronts:
            return missing
        # The brush is handled last. A clear rim can leave a slot unused
        # after the car and a different uncertain object have been queried.
        if fallback and item=='toothbrush' and key in used and 'pack: identify car nose' in used:
            key=text_prompt
        if key in used or len(used)>=3:
            return missing
        used.add(key)
        if fallback:
            queried_fronts.add(item)
        frame = tools._obs(primitives)['vision'][camera]['color']
        prompt = ('In this {width} by {height} wrist RGB, identify the toy car. '
                  'Mark its FRONT bumper center first and REAR bumper center second, '
                  'using the hood, windshield, spoiler and lights. Return two '
                  '[column,row] pairs in original pixels, or null if unsure. No tools.')
        if fallback:
            front, back = orientation_items[item]
            prompt = ('In this {width} by {height} current RGB, find the visible '+item+
                      '. Mark its '+front+' first and its '+back+' second. Return two '
                      '[column,row] pairs in original pixels or null if either is obscured. No tools.')
            points = image_points(frame, out, prompt, 'astra_pack_front_'+item+'.json')
        elif text_prompt == 'pack: initial rim':
            points = rim_hint(frame, out)
        elif text_prompt == 'pack: remeasure shifted rim':
            points = image_points(frame, out, RIM_PROMPT, 'astra_pack_moved_rim.json')
        else:
            points = image_points(frame, out, prompt, 'astra_pack_car.json')
        if not points:
            return missing
        front, rear = np.array(points)
        if np.linalg.norm(front - rear) < 8:
            return missing
        return dict(found=True, camera=camera, text_prompt=text_prompt, score=1.,
                    centroid_rc=front[::-1].tolist(), box_px=[*np.minimum(front, rear), *np.maximum(front, rear)])
    return segment
