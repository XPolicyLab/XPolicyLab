from unittest.mock import patch

from .episode_table import episode_table
from .hang_mugs_perception import calibrated_sight


def prepare_toast_observations(stack, bridge, out):
    from pyrualean.hosts import robodojo_tools as tools

    stack.enter_context(episode_table(bridge.get_obs()['state'], 0.768,
                                      'laptop_rgb_calibration.json: public arm-motion fit', out))
    calibrated_sight(stack, bridge)
    original_grip = tools.grip

    def grip_from_joint_state(*args, **kwargs):
        result = original_grip(*args, **kwargs)
        result.pop('width_m', None)
        return result

    stack.enter_context(patch.object(tools, 'GRIP_ZERO_M', 0.0))
    stack.enter_context(patch.object(tools, 'GRIP_SPAN_M', 0.0))
    stack.enter_context(patch.object(tools, 'grip', grip_from_joint_state))
