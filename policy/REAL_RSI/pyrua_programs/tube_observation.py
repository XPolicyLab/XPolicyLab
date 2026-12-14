"""Construct the insert_tubes observation from RGB and robot proprioception."""


def tube_observation(obs, status):
    return {
        'vision': {name: {'color': obs['vision'][name]['color']} for name in
                   ('cam_head', 'cam_left_wrist', 'cam_right_wrist')},
        'state': {key: obs['state'][key] for key in
                  (arm + suffix for arm in ('left', 'right')
                   for suffix in ('_ee_pose', '_arm_joint_state', '_ee_joint_state'))},
        'instruction': obs.get('instruction'),
        'additional_info': {'pyrualean': {key: status[key] for key in
                                         ('step', 'step_limit', 'pictures_behind') if key in status}},
    }
