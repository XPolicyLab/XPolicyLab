import numpy as np
from . import kinematics as kin

def plan(hole, arm, current, joints, camera_relative):
    target = hole[:3, 3] + 0.02 * hole[:3, 1] + [0, 0, 0.05]
    # Leave the tip above the donor fingertips in the image at insertion height.
    pitch = np.deg2rad(-16)
    tilt = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)],
                     [0, np.sin(pitch), np.cos(pitch)]])
    options = []
    for sign in [-1, 1]:
        for dist in [0.16]:
            for side in [0.1, 0.06]:
                eye = target + sign * dist * hole[:3, 1] + [(-1 if arm == 'left' else 1) * side, 0, 0.06]
                forward = target - eye
                forward /= np.linalg.norm(forward)
                up = np.array([0, 0, 1.0])
                y = up - forward * (up @ forward)
                y /= np.linalg.norm(y)
                x = np.cross(forward, y)
                ct = np.eye(4)
                ct[:3, :3] = np.column_stack([x, y, -forward]) @ tilt
                ct[:3, 3] = eye
                ee = ct @ np.linalg.inv(camera_relative)
                if ee[2, 3] < 0.84:
                    continue
                q, ok = kin.ik(ee[:3, 3], ee[:3, :3], arm, joints, iters=60)
                if ok:
                    travel = float(np.linalg.norm(ee[:3, 3] - current[:3, 3]))
                    options.append((travel, ee, dict(sign=sign, range_m=dist, side_m=side, travel_m=travel)))
    if not options:
        return (None, dict(accepted=False, reason='no_reachable_view'))
    _, ee, info = min(options, key=lambda x: x[0])
    return (ee, dict(accepted=True, **info))
