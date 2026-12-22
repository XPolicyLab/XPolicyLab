"""Public snapshot, wire encoding and wrist transform shared by Twin services."""
import json

import numpy as np
from scipy.spatial.transform import Rotation


def public_frame(m, instruction):
    arms = {}
    for side, arm in m['state']['arms'].items():
        meta = arm.get('metadata', {})
        arms[side] = {k:arm[k] for k in ('control_pose','joints','gripper','gripper_command') if k in arm}
        arms[side].update({k:meta[k] for k in ('T_world_from_root','gripper_opening_m',
                          'gripper_target_opening_m','gripper_applied_target_opening_m',
                          'gripper_in_close_deadband','gripper_deadband_max_m') if k in meta})
    return dict(instruction=instruction, arms=arms,
                cameras={name:{k:cam.get(k) for k in ('image_size','intrinsic_K','T_world_from_optical')}
                         for name,cam in m['cameras'].items()})


def wire(obj):
    return json.dumps(obj,ensure_ascii=True,separators=(',',':'),allow_nan=False)


def wrist(arm):
    out = np.eye(4)
    pose = arm['control_pose']
    out[:3,:3] = Rotation.from_quat(pose['quaternion'],scalar_first=True).as_matrix()
    out[:3,3] = pose['position']
    return out
