"""Calibrate PyRUA's RGB perception for the task-dedicated mug policy."""
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from .episode_table import episode_table
from ..model import pose_matrix
from .swap_astra import image_points


def prepare_mug_episode(stack, bridge, frame, out):
    from pyrualean.hosts import robodojo_tools as tools

    root = Path(__file__).parent
    geometry = json.loads((root / 'hang_mugs_geometry.json').read_text())
    episode_table_context = episode_table(bridge.get_obs()['state'], geometry['table'], 'src/hang_mugs_rgb_fit.json', out)
    stack.enter_context(episode_table_context)
    cameras = calibrated_sight(stack, bridge, head_camera=json.loads((root / 'hang_mugs_head.json').read_bytes()))
    grip = tools.grip

    def grip_from_opening(*args, **kwargs):
        result = grip(*args, **kwargs)
        # The optional metric width uses a separate calibration on simulator objects.
        result.pop('width_m', None)
        return result

    stack.enter_context(patch.object(tools, 'grip', grip_from_opening))
    prompt = ('In this {width} by {height} RGB image, point to where the vertical mug rack pole '
              'meets its base disc. Return [[column,row]] in original pixels or null if hidden. Use no tools.')
    marks = image_points(frame, out, prompt, 'astra_mug_base.json', counts=(1,))
    return f'MUG_GEOMETRY = {geometry!r}\nMUG_CAMERAS = {cameras!r}\nMUG_BASE_PIXEL = {marks[0] if marks else None!r}\n'


def calibrated_sight(stack, bridge, head_camera=None):
    from pyrualean.hosts import robodojo_sight as sight

    cameras = json.loads(Path(__file__).with_name('laptop_rgb_calibration.json').read_text())['cameras']
    if head_camera is not None:
        cameras['cam_head'] = head_camera
    head, wrist = cameras['cam_head'], cameras['cam_left_wrist']
    stack.enter_context(patch.object(sight, 'head_view', lambda: sight.View(head['K'], head['T'])))
    stack.enter_context(patch.object(sight, 'wrist_view', lambda ee: sight.View(
        wrist['K'], pose_matrix(ee) @ wrist['mount'])))
    def visible_gripper(view, state, own=None, **kwargs):
        # Wrist fingers enter from the lower border even when the robot changes pose.
        # Use the current colour frame instead of projecting depth-derived finger boxes.
        camera = f'cam_{own}_wrist' if own else 'cam_head'
        rgb = np.asarray(bridge.get_obs()['vision'][camera]['color'])
        dark = (rgb.max(axis=2) < 70).astype(np.uint8)
        _, labels = cv2.connectedComponents(dark)
        borders = np.r_[labels[-1], labels[len(labels)//2:, 0], labels[len(labels)//2:, -1]]
        return np.isin(labels, np.unique(borders[borders != 0]))

    stack.enter_context(patch.object(sight, 'robot_pixels', visible_gripper))
    return cameras
