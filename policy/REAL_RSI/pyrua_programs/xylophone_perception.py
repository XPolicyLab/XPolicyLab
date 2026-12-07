"""Bind RGB/proprio calibration for the xylophone's colour-mask triangulation."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .episode_table import episode_table
from ..model import pose_matrix
from .swap_astra import image_points


def calibrated_views(stack, state, table_z, source, out):
    from pyrualean.hosts import robodojo_sight as sight
    from pyrualean.hosts import robodojo_tools as tools

    root = Path(__file__).parent
    cameras = json.loads((root / 'laptop_rgb_calibration.json').read_text())['cameras']
    bases = stack.enter_context(episode_table(state, table_z, source, out))

    def view(camera, shown_state):
        cal = cameras[camera]
        pose = cal['T'] if camera == 'cam_head' else pose_matrix(shown_state[cal['ee_key']]) @ cal['mount']
        return sight.View(cal['K'], pose)

    stack.enter_context(patch.object(tools, '_view', view))
    # Use only the actual segmentation masks in multi-view geometry.
    stack.enter_context(patch.object(sight, 'robot_pixels', lambda view, *a, **kw: np.zeros(view.shape, bool)))
    return cameras, bases


def prepare_episode(stack, state, head_rgb, out):
    from pyrualean.hosts import robodojo_kinematics as kin

    geometry = json.loads(Path(__file__).with_name('xylophone_geometry.json').read_text())
    cameras, bases = calibrated_views(stack, state, geometry['table_z'], 'src/play_Xylophone_rgb_fit.json', out)
    prompt = ('In this {width} by {height} RGB image, point to the centre of the round pink head '
              'of the mallet. Return [[column,row]] in original pixels or null if unclear. Use no tools.')
    marks = image_points(head_rgb, out, prompt, 'astra_mallet.json', counts=(1,))
    return (f'FIT = {geometry!r}\nARM_BASES = {bases!r}\nCAMERAS = {cameras!r}\n'
            f'TCP_OFF = {kin.TCP_OFFSET!r}\nTIP_OFF = {kin.TIP_OFFSET!r}\n'
            f'ASTRA_PIXEL = {marks[0] if marks else None!r}\n')
