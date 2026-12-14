"""Pose/command grasp-phase heuristic. Does not read images or gripper feedback."""
from collections import deque
import math
import numpy as np


class PoseGripController:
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

    def __init__(self):
        self.states = {}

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
            s = self.states.setdefault((env_idx, side), dict(phase='idle', poses=deque(maxlen=3),
                previous_target=None, closing_start=None, minimum=None, anchor=None, age=0,
                hold_reference=None, release_count=0, soft_release_count=0))
            old_phase = s['phase']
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
                    print('[POSE_GRIP_RELEASE] env=%s side=%s reason=%s raw_target=%.6f hold_reference=%.6f' %
                          (env_idx, side, release_reason, target, s['hold_reference']), flush=True)
                s.update(phase='idle', closing_start=None, minimum=None, anchor=None, age=0,
                         hold_reference=None, release_count=0, soft_release_count=0)
                s['poses'].clear(); s['poses'].append(pose.copy())
            elif descending:
                # Block only NEW overrides; an existing grasp remains latched
                # during downward transport. Keep history to detect continued descent.
                s.update(phase='idle', closing_start=None, minimum=None, anchor=None, age=0)
                if old_phase != 'idle':
                    print('[POSE_GRIP_DESCENT_VETO] env=%s side=%s recent_drop_mm=%.3f anchor_drop_mm=%.3f raw_target=%.6f' %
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
                print('[POSE_GRIP] env=%s side=%s %s->%s raw_target=%.6f xyz=%s' %
                    (env_idx, side, old_phase, s['phase'], target, pose[:3].tolist()), flush=True)
        return result
