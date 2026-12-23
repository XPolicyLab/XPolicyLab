"""Bounded joint-space return to the measured episode start."""
from collections.abc import Callable

import numpy as np

from XPolicyLab.policy.HoloAgent_1_preview.agent.services.environment.contracts import EnvironmentState, JointCommand, JointTarget, RequestRejected, StepReceipt
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.gripper.contracts import HomeRequest, MoveRequest, MoveTarget
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.gripper.pose import quaternion_to_rpy

HOME_TOLERANCE_RAD = .01
HOME_SWING_STEPS = 25
HOME_INCREMENT_RAD = .2


def run_home(request: HomeRequest, read: Callable[[], EnvironmentState], move: Callable[[MoveRequest], dict],
             advance: Callable[[JointCommand], StepReceipt], check_motion: Callable) -> dict:
    start = state = read()
    goals = {name: np.asarray(joints) for name, joints in request.initial_joints.items()}
    if not goals or not goals.keys() <= start.arms.keys() or any(not arm.joints for arm in start.arms.values()):
        raise RequestRejected('Missing measured home joints')
    if any(len(goal) != len(start.arms[name].joints) for name, goal in goals.items()):
        raise RequestRejected('Initial and measured joint counts differ')

    def errors() -> dict[str, float]:
        return {name: float(np.max(np.abs(goal - state.arms[name].joints))) for name, goal in goals.items()}

    lifts = {}
    steps = swings = 0

    def result(reason: str, evidence=None) -> dict:
        measured = errors()
        reached = max(measured.values()) <= HOME_TOLERANCE_RAD
        return {'stop_reason': reason, 'stop_evidence': evidence, 'reached': reached,
                'max_joint_error_rad': measured, 'joint_tolerance_rad': HOME_TOLERANCE_RAD,
                'steps_executed': steps, 'executed_native_steps': state.native_steps - start.native_steps,
                'swing_steps': swings, 'lifts': lifts, 'no_execution': steps == 0}

    for name in goals:
        pose = state.arms[name].control_pose
        if state.ended:
            return result('native_end')
        if errors()[name] <= HOME_TOLERANCE_RAD or pose.position[2] >= request.lift_below_m:
            continue
        for fraction in (1., 2 / 3, 1 / 3):
            height = request.lift_m * fraction
            target = MoveTarget(arm=name, pose=(*pose.position[:2], pose.position[2] + height,
                                                *quaternion_to_rpy(pose.quaternion)))
            feedback = move(MoveRequest(targets=[target], profile='precision', preflight=True))
            state = read()
            steps += feedback['steps_executed']
            lifts[name] = {'requested_m': height, 'stop_reason': feedback['stop_reason'],
                           'measured_rise_m': state.arms[name].control_pose.position[2] - pose.position[2]}
            if feedback['stop_reason'] == 'pose_reached':
                break
            if feedback['stop_reason'] != 'preflight_rejected' or not feedback['no_execution']:
                return result('lift_stopped', feedback)
        else:
            return result('lift_rejected', feedback['stop_evidence'])

    while max(errors().values()) > HOME_TOLERANCE_RAD:
        if state.ended:
            return result('native_end')
        if swings >= HOME_SWING_STEPS or state.metadata.get('remaining_steps') == 0:
            return result('budget_exhausted')
        scale = min(1., HOME_INCREMENT_RAD / max(errors().values()))
        targets = {}
        for name, arm in state.arms.items():
            joints = (arm.joints + scale * (goals[name] - arm.joints) if name in goals else start.arms[name].joints)
            if np.max(np.abs(np.subtract(joints, arm.joints))) > .25:
                return result('held_arm_deviation', {'arm': name})
            targets[name] = JointTarget(joints=list(joints), gripper=start.arms[name].gripper_command)
        receipt = advance(JointCommand(arms=targets))
        previous, state = state, receipt.state
        if not receipt.accepted:
            return result('joint_step_rejected', receipt.diagnostics)
        swings += 1
        steps += 1
        motion, unsafe = check_motion(previous, state, set(goals))
        if unsafe:
            return result('unsafe_motion', {'arms': motion, 'unsafe_arms': unsafe})
    return result('home_reached')
