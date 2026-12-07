"""Calibrate the task-dedicated PyRUA motion server from public robot observations."""
from contextlib import contextmanager
import threading

import numpy as np

from ..model import pose_matrix


_MOTION_LOCK = threading.Lock()


@contextmanager
def measured_motion(state, table_z):
    from pyrualean.hosts import robodojo_kinematics as kin

    bases = {}
    for arm in kin.ARMS:
        joints = np.asarray(state[f'{arm}_arm_joint_state'], float).reshape(6)
        ee = np.asarray(state[f'{arm}_ee_pose'], float).reshape(7)
        if not np.isfinite(np.r_[joints, ee]).all() or np.linalg.norm(ee[3:]) < 1e-6:
            raise ValueError(f'invalid public {arm} pose or joints')
        local = np.eye(4)
        for origin, axis, angle in zip(kin._ORIGINS, kin._AXES, joints, strict=True):
            local = local @ origin @ kin._homogeneous(kin._axis_angle(axis, angle), (0, 0, 0))
        bases[arm] = pose_matrix(ee) @ np.linalg.inv(local)

    plane = (-np.inf, np.inf)
    with _MOTION_LOCK:
        previous = kin._BASE_T, kin.TABLE_Z, kin.TABLE_X, kin.TABLE_Y
        try:
            kin._BASE_T, kin.TABLE_Z, kin.TABLE_X, kin.TABLE_Y = bases, table_z, plane, plane
            yield {arm: matrix.tolist() for arm, matrix in bases.items()}
        finally:
            kin._BASE_T, kin.TABLE_Z, kin.TABLE_X, kin.TABLE_Y = previous
