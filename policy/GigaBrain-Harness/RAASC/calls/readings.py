"""Reading calls: job (the task and the arms' start poses) and status (the steps used and the arms now)."""

from __future__ import annotations

import numpy as np

from ..arms.judge import known_arm, printed_angles
from .state_reports import ArmReport, JobInfo, Pose, RobotReport


def _rounded(values, digits: int) -> tuple[float, ...]:
    return tuple(round(float(v), digits) for v in values)


def job(software) -> JobInfo:
    poses = {arm: software.operator.arms[arm].start_pose for arm in software.rig.arms}
    starts = {arm: Pose(_rounded(pose[:3, 3], 3), printed_angles(pose[:3, :3])) for arm, pose in poses.items()}
    snap = software.snap
    return JobInfo(snap.instruction, starts)


def arm_report(software, arm) -> ArmReport:
    operator, reading = software.operator, software.snap.arms[arm]
    grip_goal = float(operator.arms[arm].grip_goal)
    pose = operator.grasp_frame(arm)
    away, turned = operator.from_home(arm)
    width = float(software.rig.gripper.gap(float(reading.gripper), operator.squeezing(arm)))
    place, angles, rotation = _rounded(pose[:3, 3], 4), printed_angles(pose[:3, :3]), np.array(pose[:3, :3], float)
    return ArmReport(arm, place, angles, round(float(reading.gripper), 3), grip_goal, operator.holding(arm), _rounded(reading.joints, 4),
                     1000.0 * away, turned, width_m=width, R=rotation, _home_off_m=float(away))


def status(software, arm=None) -> RobotReport | ArmReport:
    if arm is not None:
        return arm_report(software, known_arm(arm))
    snap = software.snap
    return RobotReport(snap.step, {name: arm_report(software, name) for name in software.rig.arms})
