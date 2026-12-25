"""Unified action postprocessing for gripper commands across tasks.

Uses wrist poses and model commands without images or gripper feedback."""
from collections import deque
import math
import numpy as np


class UnifiedActionPostprocessor:
    STABLE_POSITION = .002
    STABLE_ANGLE = math.radians(2)
    CLOSING_DROP = .04
    CLOSING_TARGET_MAX = .6
    OPEN_STEP = .015
    OPEN_FROM_MIN = .025
    HOLD_OPEN_ABSOLUTE = .6
    HOLD_OPEN_RISE = .15
    HOLD_OPEN_CONFIRM = 2
    HOLD_SOFT_RISE = .10
    HOLD_SOFT_CONFIRM = 3
    LIFT = .004
    TRANSPORT = .008
    DESCENT_TOLERANCE = .002
    MAX_CANDIDATE_STEPS = 25
    BLOCKED_Z_ERROR = .005
    BLOCKED_CONFIRM = 3
    BLOCKED_Z_RANGE = .002
    BLOCKED_XY_RANGE = .005
    BLOCKED_ANGLE_RANGE = math.radians(2)
    NEAR_STALL_Z_RANGE = .0025
    NEAR_STALL_MIN_ERROR = .006
    NEAR_STALL_FINAL_ERROR = .010
    NEAR_STALL_TARGET_DROP = .003
    NEAR_STALL_XY_RANGE = .003
    NEAR_STALL_ANGLE_RANGE = math.radians(1)
    RETRACT_TOLERANCE = .001
    CLAMP_BYPASS_MIN_STEPS = 5

    def __init__(self, blocked_descent_release=True):
        self.states = {}
        self.blocked_descent_release = bool(blocked_descent_release)

    def _blocked_descent(self, s, pose, requested_pose):
        """Compare the observation with the PREVIOUS executed pose request.

        Three observations with downward residual >=5mm and <=2mm vertical
        travel indicate a kinematic stall, not a measured contact force.
        Lateral/rotational transport and an upward retraction do not qualify.
        """
        history = s['blocked_history']
        previous = s['previous_pose_target']
        if s['phase'] != 'holding' or previous is None:
            history.clear()
            return None
        if requested_pose[2] > previous[2] + self.RETRACT_TOLERANCE:
            history.clear()
            return None
        residual = float(pose[2] - previous[2])
        if residual < self.BLOCKED_Z_ERROR:
            history.clear()
            return None
        history.append((pose.copy(), residual, float(previous[2])))
        if len(history) < self.BLOCKED_CONFIRM:
            return None
        poses = [item[0] for item in history]
        z_range = max(p[2] for p in poses) - min(p[2] for p in poses)
        min_residual = min(item[1] for item in history)
        mode = 'stationary'
        xy_limit = self.BLOCKED_XY_RANGE
        angle_limit = self.BLOCKED_ANGLE_RANGE
        if z_range > self.BLOCKED_Z_RANGE:
            if (
                z_range > self.NEAR_STALL_Z_RANGE
                or min_residual < self.NEAR_STALL_MIN_ERROR
                or residual < self.NEAR_STALL_FINAL_ERROR
                or history[0][2] - history[-1][2] < self.NEAR_STALL_TARGET_DROP
            ):
                return None
            mode = 'near_stall'
            xy_limit = self.NEAR_STALL_XY_RANGE
            angle_limit = self.NEAR_STALL_ANGLE_RANGE
        for i, a in enumerate(poses):
            for b in poses[i + 1:]:
                if np.linalg.norm(a[:2] - b[:2]) > xy_limit or self.angle(a[3:], b[3:]) > angle_limit:
                    return None
        return min_residual, mode

    @staticmethod
    def angle(a, b):
        dot = abs(float(np.dot(a, b))) / (float(np.linalg.norm(a)) * float(np.linalg.norm(b)))
        return 2 * math.acos(min(1., dot))

    def apply(self, action, state, env_idx):
        result = dict(action)
        for side in ('left', 'right'):
            key = side + '_ee_joint_state'
            pose = np.asarray(state[side + '_ee_pose'], dtype=float).reshape(-1)
            command = np.asarray(action[key], dtype=float).reshape(-1)
            if (pose.shape != (7,) or not np.isfinite(pose).all() or
                    np.linalg.norm(pose[3:]) < 1e-8 or command.size != 1 or not np.isfinite(command).all()):
                raise ValueError('Expected finite measured wrist pose and scalar gripper command')
            target = float(command[0])
            requested_pose = None
            if self.blocked_descent_release:
                requested_pose = np.asarray(action[side + '_ee_pose'], dtype=float).reshape(-1)
                if (requested_pose.shape != (7,) or not np.isfinite(requested_pose).all() or
                        np.linalg.norm(requested_pose[3:]) < 1e-8):
                    raise ValueError('Expected finite requested wrist pose for blocked descent detection')
            s = self.states.setdefault((env_idx, side), dict(phase='idle', poses=deque(maxlen=3),
                previous_target=None, closing_start=None, minimum=None, anchor=None, age=0,
                hold_reference=None, release_count=0, soft_release_count=0,
                blocked_history=deque(maxlen=self.BLOCKED_CONFIRM), previous_pose_target=None,
                clamp_bypass_age=0))
            old_phase = s['phase']
            if self.blocked_descent_release:
                if s['phase'] == 'clamp_bypass':
                    s['clamp_bypass_age'] += 1
                    # Keep each raw command while the clamp is bypassed. Re-arm
                    # after a minimum interval and an explicit model open.
                    if s['clamp_bypass_age'] >= self.CLAMP_BYPASS_MIN_STEPS and target >= self.HOLD_OPEN_ABSOLUTE:
                        s.update(phase='idle', closing_start=None, minimum=None, anchor=None, age=0,
                                 hold_reference=None, release_count=0, soft_release_count=0)
                        s['poses'].clear()
                        print('[UNIFIED_ACTION_POSTPROCESSING_CLAMP_BYPASS_DONE] env=%s side=%s raw_target=%.6f' %
                              (env_idx, side, target), flush=True)
                    s['blocked_history'].clear()
                    s['previous_pose_target'] = requested_pose.copy()
                    s['previous_target'] = target
                    continue
                blocked_error = self._blocked_descent(s, pose, requested_pose)
                s['previous_pose_target'] = requested_pose.copy()
                if blocked_error is not None:
                    min_residual, release_mode = blocked_error
                    s.update(phase='clamp_bypass', closing_start=None, minimum=None, anchor=None, age=0,
                             hold_reference=None, release_count=0, soft_release_count=0, clamp_bypass_age=1)
                    s['blocked_history'].clear()
                    s['poses'].clear()
                    s['previous_target'] = target
                    # The result already contains this step's original model command.
                    print('[UNIFIED_ACTION_POSTPROCESSING_BLOCKED_RELEASE] env=%s side=%s mode=%s residual_min_mm=%.3f '
                          'confirm=%s raw_target=%.6f grip_source=model tcp_z=%.6f target_z=%.6f' %
                          (env_idx, side, release_mode, min_residual*1000, self.BLOCKED_CONFIRM,
                           target, pose[2], requested_pose[2]), flush=True)
                    continue
            previous = s['previous_target']
            opening = previous is not None and (target - previous > self.OPEN_STEP or
                (s['minimum'] is not None and target - s['minimum'] > self.OPEN_FROM_MIN))
            release_reason = None
            if s['phase'] == 'holding':
                # Use raw model intent, clipped only for judging opening.
                # Never compare against the forced-zero command or a noisy minimum.
                intent = min(1., max(0., target))
                rise = intent - s['hold_reference']
                s['release_count'] = s['release_count'] + 1 if rise >= self.HOLD_OPEN_RISE - 1e-8 else 0
                s['soft_release_count'] = s['soft_release_count'] + 1 if rise >= self.HOLD_SOFT_RISE - 1e-8 else 0
                release_reason = ('clear_open' if intent >= self.HOLD_OPEN_ABSOLUTE else
                    'confirmed_open' if s['release_count'] >= self.HOLD_OPEN_CONFIRM else
                    'sustained_open' if s['soft_release_count'] >= self.HOLD_SOFT_CONFIRM else None)
                opening = release_reason is not None
            jump = bool(s['poses']) and (np.linalg.norm(pose[:3]-s['poses'][-1][:3]) > .08 or
                self.angle(pose[3:], s['poses'][-1][3:]) > math.radians(35))
            s['poses'].append(pose.copy())
            recent_drop = max(p[2] for p in s['poses']) - pose[2]
            anchor_drop = (s['anchor'][2] - pose[2]) if s['phase'] == 'candidate' else 0.
            descending = s['phase'] != 'holding' and max(recent_drop, anchor_drop) > self.DESCENT_TOLERANCE + 1e-9
            if opening or jump or target > self.CLOSING_TARGET_MAX:
                if release_reason:
                    print('[UNIFIED_ACTION_POSTPROCESSING_RELEASE] env=%s side=%s reason=%s raw_target=%.6f hold_reference=%.6f' %
                          (env_idx, side, release_reason, target, s['hold_reference']), flush=True)
                s.update(phase='idle', closing_start=None, minimum=None, anchor=None, age=0,
                         hold_reference=None, release_count=0, soft_release_count=0)
                s['poses'].clear(); s['poses'].append(pose.copy())
            elif descending:
                # Block only NEW overrides; an existing grasp remains latched
                # during downward transport. Keep history to detect continued descent.
                s.update(phase='idle', closing_start=None, minimum=None, anchor=None, age=0)
                if old_phase != 'idle':
                    print('[UNIFIED_ACTION_POSTPROCESSING_DESCENT_VETO] env=%s side=%s recent_drop_mm=%.3f anchor_drop_mm=%.3f raw_target=%.6f' %
                          (env_idx, side, recent_drop*1000, anchor_drop*1000, target), flush=True)
            else:
                if previous is not None and previous-target > .005 and s['closing_start'] is None:
                    s.update(phase='closing', closing_start=previous, minimum=target)
                if s['closing_start'] is not None:
                    s['minimum'] = min(s['minimum'], target)
                if s['phase'] == 'closing' and len(s['poses']) == 3:
                    ps = list(s['poses'])
                    stable = all(np.linalg.norm(b[:3]-a[:3]) <= self.STABLE_POSITION and
                        self.angle(a[3:], b[3:]) <= self.STABLE_ANGLE for a,b in zip(ps, ps[1:]))
                    if stable and s['closing_start']-s['minimum'] >= self.CLOSING_DROP:
                        s.update(phase='candidate', anchor=pose.copy(), age=0)
                elif s['phase'] == 'candidate':
                    s['age'] += 1
                    displacement = pose[:3]-s['anchor'][:3]
                    if displacement[2] >= self.LIFT or np.linalg.norm(displacement[:2]) >= self.TRANSPORT:
                        s.update(phase='holding', hold_reference=min(1., max(0., target)),
                                 release_count=0, soft_release_count=0)
                    elif s['age'] >= self.MAX_CANDIDATE_STEPS:
                        s.update(phase='idle', closing_start=None, minimum=None, anchor=None, age=0)
                if s['phase'] == 'holding':
                    result[key] = np.zeros_like(np.asarray(action[key]), dtype=np.float32)
            s['previous_target'] = target
            if old_phase != s['phase']:
                print('[UNIFIED_ACTION_POSTPROCESSING] env=%s side=%s %s->%s raw_target=%.6f xyz=%s' %
                    (env_idx, side, old_phase, s['phase'], target, pose[:3].tolist()), flush=True)
        return result
