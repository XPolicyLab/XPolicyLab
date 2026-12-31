# Copyright 2026 Qoo Tech (Q0-Preview) and RPent-RSI contributors.
# Licensed under the Apache License, Version 2.0; see third_party/LICENSE.Q0-Preview.Apache-2.0.
# Derived from Q0-Preview XPolicyLab/policy/Q0_Preview/controller/executor.py.
# Changes: package paths; each plan reports its control-step cost by kind (plan_step_cost in the feedback);
# widening gripper commands step twice as fast as narrowing ones, clamping closes take full close settle while
# non-clamping widths take open settle, and post-motion convergence stops once the arm comes to rest; each gripper
# event reports the finger gap and possession measured from the wrist image after settling; dry_run plans a group
# without moving (feasibility and step cost for robot.check in the planner's code); the arms present, the tracking
# lag and the arrival tolerance are the robot body's (unchanged on the ARX X5).
"""Synchronous dual-arm executor, independent of API and simulator implementation."""
from __future__ import annotations
import math
from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation
from ..protocol import ARMS, MAX_GROUP_SECONDS, contact_error, validate_plan, validate_decision
from .reach import UNREACHABLE, explain, reachable_instead
from .robot_geometry import gripper_for_gap, jaw_gap_mm
from ..gripper_gap import event_text

GRIPPER_COMMAND_STEP = .15
#: Opening moves the fingers outward away from any contact, so widening steps at twice the narrowing increment.
GRIPPER_WIDEN_STEP = .30
GRIPPER_SETTLE_STEPS = 2
GRIPPER_CLOSE_SETTLE_STEPS = 6
GRIPPER_EPS = 1e-5
CONVERGE_ARRIVED_M, CONVERGE_ARRIVED_DEG = .003, 3.
CONVERGE_ACCEPT_M, CONVERGE_ACCEPT_DEG = .005, 5.
CONVERGE_PROGRESS_M, CONVERGE_PROGRESS_DEG = .0002, .1
CONVERGE_STALL_STEPS = 2
CONVERGE_MAX_STEPS = 12


def execution_limits(arrival_tolerance_m=CONVERGE_ACCEPT_M):
    from .motion import JOINT_SPEED_RAD_S, START_STOP_RAMP_S
    return {'joint_speed_rad_s': JOINT_SPEED_RAD_S,
            'controller': 'ramped', 'endpoint_ramp_s': START_STOP_RAMP_S,
            'max_group_sim_seconds': MAX_GROUP_SECONDS,
            'gripper_command_delta_per_step': GRIPPER_COMMAND_STEP,
            'gripper_widen_delta_per_step': GRIPPER_WIDEN_STEP, 'gripper_settle_steps': GRIPPER_SETTLE_STEPS,
            'gripper_close_settle_steps': GRIPPER_CLOSE_SETTLE_STEPS,
            'convergence': {'arrived_mm': CONVERGE_ARRIVED_M*1000, 'arrived_deg': CONVERGE_ARRIVED_DEG,
                            'cancel_beyond_mm': float(arrival_tolerance_m)*1000, 'cancel_beyond_deg': CONVERGE_ACCEPT_DEG,
                            'stall_steps': CONVERGE_STALL_STEPS, 'max_steps': CONVERGE_MAX_STEPS},
            'timing_note': f'One joint-speed cap: {JOINT_SPEED_RAD_S:g} rad/s, with {START_STOP_RAMP_S:g} s startup and stopping ramps. Positive duration_s may lengthen playback. No-op motion consumes zero steps.'}


class Replan(RuntimeError):
    """Stop the current action; obtain fresh observations before planning again."""


class StopExecution(RuntimeError):
    """A policy lifecycle/budget stop, including during a visual review."""


class Ended(RuntimeError):
    pass


def angle(a, b):
    return float(Rotation.from_matrix(a.T @ b).magnitude())


class Executor:
    def __init__(self, backend, trace=lambda event: None, deadline_check=lambda: None):
        self.b = backend
        self.trace = trace
        self.deadline_check = deadline_check
        self.group_count = 0
        self.last_replan = None
        self.last_feedback = None
        self._active_goals = {}

    def _step(self, q, g, group=None):
        self.deadline_check()
        if self.b.ended():
            raise Ended()
        self.b.step_phase = self.last_feedback['phase'] if self.last_feedback else 'execution'
        if hasattr(self.b, 'set_collision_grippers'):
            self.b.set_collision_grippers(self.b.gripper_commands(), g)
            self.b.collision_context = {'phase': self.b.step_phase}
            self.b.validate_pair(q)
        self.b.step(q, g)
        if self.last_feedback is not None:
            self.last_feedback['executed_steps'] += 1
        if self.b.ended():
            raise Ended()
        if hasattr(self.b, 'set_collision_grippers'):
            self.b.set_collision_grippers(g, g)
        self.b.validate_pair(self.b.joints())
        if group is not None:
            for arm in getattr(self.b, 'arms', ARMS):
                if group.get(arm) is not None:
                    self._contact(group[arm], self.b.pose(arm), 'execution')

    @staticmethod
    def _gripper_targets(group, when, starts):
        goals = starts.copy()
        for a in starts:  # the arms present (a one-arm platform has one)
            c = group['grippers'][a]
            if c['when'] != when or c['command'] == 'keep':
                continue
            goals[a] = {'open': 1., 'close': 0.}.get(c['command'],
                gripper_for_gap(c['width_mm']) if c['command'] == 'width' else starts[a])
        return {a: starts[a] if abs(goals[a]-starts[a]) <= GRIPPER_EPS else goals[a] for a in starts}

    @staticmethod
    def _settle_steps(starts, goals):
        # A clamping close (goal near 0) gets the full stationary close settle; intermediate pre-shape widths use open settle.
        return (GRIPPER_CLOSE_SETTLE_STEPS
                if any(goals[a] < starts[a]-GRIPPER_EPS and goals[a] <= 0.05 for a in goals)
                else GRIPPER_SETTLE_STEPS)

    @staticmethod
    def _ramp_lengths(starts, goals):
        narrow = max([starts[a]-goals[a] for a in goals if goals[a] < starts[a]-GRIPPER_EPS], default=0.)
        widen = max([goals[a]-starts[a] for a in goals if goals[a] > starts[a]+GRIPPER_EPS], default=0.)
        n_narrow = math.ceil(narrow/GRIPPER_COMMAND_STEP - 1e-9) if narrow > 0 else 0
        n_widen = math.ceil(widen/GRIPPER_WIDEN_STEP - 1e-9) if widen > 0 else 0
        return n_narrow, n_widen

    @classmethod
    def _gripper_event_steps(cls, starts, goals):
        if goals == starts:
            return 0
        return max(1, *cls._ramp_lengths(starts, goals)) + cls._settle_steps(starts, goals)

    def _gripper_step_budget(self, group):
        starts, steps = self.b.gripper_commands().copy(), 0
        for when in ('before', 'after'):
            goals = self._gripper_targets(group, when, starts)
            steps += self._gripper_event_steps(starts, goals)
            starts = goals
        return steps

    def _grippers(self, group, when):
        starts = self.b.gripper_commands().copy()
        goals = self._gripper_targets(group, when, starts)
        if hasattr(self.b, 'gripper_estimates'):
            old_widths = dict(self.b.held_width_mm)
            new_widths = self.b.gripper_estimates(group, when)
            if goals != starts:
                self.b.set_collision_grippers(starts, goals, old_widths, new_widths)
                self.b.collision_context = {'phase': when+'_gripper'}
                self.b.validate_pair(self.b.joints())
            self.b.held_width_mm = {a: old_widths[a] if goals[a] > starts[a] else new_widths[a] for a in goals}
        if goals == starts:
            if hasattr(self.b, 'gripper_estimates'):
                self.b.held_width_mm = new_widths
            return
        q = self.b.joints()
        n_narrow, n_widen = self._ramp_lengths(starts, goals)
        n = max(1, n_narrow, n_widen)
        for k in range(1, n + 1):
            command = {}
            for a in goals:
                span = n_narrow if goals[a] < starts[a] else n_widen
                t = 1. if span <= 0 else min(1., k/span)
                command[a] = starts[a] + t*(goals[a]-starts[a])
            self._step(q, command, group)
        # Explicit gripper event settling; no implicit open/close skills.
        settle_steps = self._settle_steps(starts, goals)
        changed = [a for a in goals if goals[a] != starts[a]]
        for _ in range(settle_steps):
            self._step(q, goals, group)
        if hasattr(self.b, 'gripper_estimates'):
            self.b.held_width_mm = new_widths
        measure = getattr(self.b, 'measured_grippers', None)
        measured = measure() if measure is not None else {}
        events = []
        for a in changed:
            m = measured.get(a)
            event = {'arm': a, 'when': when, 'settle_steps': settle_steps, 'commanded_gap_mm': jaw_gap_mm(goals[a])}
            if m is None:
                event['feedback_semantics'] = 'command only; no wrist-image measurement'
            else:
                event.update(measured_gap_mm=m['measured_gap_mm'], fingers_at_command=m['fingers_at_command'],
                             possession=m['possession'], possession_basis=m['possession_basis'],
                             result=event_text(starts[a], goals[a], jaw_gap_mm(goals[a]), m),
                             feedback_semantics='measured from the wrist image after the settle steps')
            events.append(event)
        if self.last_feedback is not None:
            self.last_feedback['gripper_events'].extend(events)
        self.trace({'event': 'gripper', 'when': when, 'command': goals, 'settle_steps': settle_steps,
                    'measured': {e['arm']: {k: e.get(k) for k in ('measured_gap_mm', 'possession', 'result')} for e in events}})

    def _prepare(self, group):
        from .motion import compile_motion
        return compile_motion(self, group)

    @staticmethod
    def _contact(target, pose, phase):
        if target['contact_constraint'] is not None:
            limit = target['contact_constraint']['tolerance_mm']/1000
            error = contact_error(target, pose)
            if error > limit + 1e-8:
                raise Replan(f'contact plane constraint violated at {phase}: error {error*1000:.3f} mm, '
                             f'limit {limit*1000:.3f} mm; use a shorter target or change the explicit pose')

    def execute_group(self, group):
        self._active_goals = {}
        self.last_timing = {}
        self.b.path_diagnostics = {}
        if hasattr(self.b, 'last_collision'):
            self.b.last_collision = None
        self.last_feedback = {'group_index': self.group_count, 'status': 'planning',
                              'phase': 'planning', 'executed_steps': 0,
                              'arrival': {}, 'gripper_events': [], 'path_diagnostics': {}}
        self._group_cost = {'arms': group['active_arms'], 'planned_motion_steps': 0, 'motion_steps': 0,
                            'automatic_motion_steps': 0}
        try:
            self._execute_group(group)
            self.last_feedback['status'] = 'complete'
        except Replan as exc:
            self.last_feedback.update(status='replan', reason=str(exc),
                                      failure_phase=self.last_feedback['phase'])
            if getattr(exc, 'collision', None) is not None:
                self.last_feedback['collision'] = deepcopy(exc.collision)
            raise
        finally:
            self._group_cost['executed_steps'] = self.last_feedback.get('executed_steps', 0)
            getattr(self, '_plan_costs', []).append(self._group_cost)
            self._update_feedback()

    def plan_step_cost(self):
        """Control steps the current plan spent, by kind: motion at the automatic timing, steps its duration_s
        added, waits, and gripper events with settling (the rest)."""
        costs = getattr(self, '_plan_costs', [])
        executed = sum(c.get('executed_steps', 0) for c in costs)
        moving = [c for c in costs if c['arms'] != 'none']
        motion = sum(c['motion_steps'] for c in moving)
        added = sum(max(0, c['planned_motion_steps'] - c['automatic_motion_steps']) for c in moving
                    if c['motion_steps'] >= c['planned_motion_steps'])
        waits = sum(c['motion_steps'] for c in costs if c['arms'] == 'none')
        convergence = sum(c.get('convergence_steps', 0) for c in costs)
        return {'executed': executed, 'motion': motion, 'motion_added_by_duration_s': min(added, motion),
                'waits': waits, 'convergence': convergence,
                'gripper_and_settling': max(0, executed - motion - waits - convergence)}

    def _update_feedback(self):
        if self.last_feedback is None or self.b.ended():
            return
        self.last_feedback['sim_time_s'] = self.b.sim_time()
        for a, (goal_p, goal_r) in self._active_goals.items():
            p, r = self.b.pose(a)
            delta = np.asarray(goal_p) - p
            self.last_feedback['arrival'][a] = {
                'remaining_translation_world_m': delta.tolist(),
                'position_error_mm': float(np.linalg.norm(delta))*1000,
                'orientation_error_deg': math.degrees(angle(r, goal_r))}

    def _execute_group(self, group):
        active, goals, qs = self._prepare(group)
        self._active_goals = goals
        timing = self.last_timing or {}
        unramped, ramp = float(timing.get('unramped_minimum_motion_s', 0.0)), float(timing.get('endpoint_ramp_s', 0.0))
        if hasattr(self, '_group_cost'):
            self._group_cost['planned_motion_steps'] = len(qs)
            self._group_cost['automatic_motion_steps'] = (
                math.ceil(max(unramped + ramp, 2 * ramp) / self.b.control_dt - 1e-10)
                if unramped > 1e-12 else 0)
        self.last_feedback['status'] = 'executing'
        if 'sampled_contact_point_speed_m_s' in self.last_timing:
            self.last_feedback['sampled_contact_point_speed_m_s'] = self.last_timing['sampled_contact_point_speed_m_s']
        self.last_feedback['path_diagnostics'] = self.last_timing.get('path_diagnostics', {})
        self.trace({'event': 'group_started', 'group': self.group_count,
                    'requested': group, 'planned_motion_steps': len(qs), 'timing': self.last_timing})
        self.last_feedback['phase'] = 'before_gripper'
        self._grippers(group, 'before')
        commands = self.b.gripper_commands()
        previous = self.b.joints()
        lag_count = 0
        tracking_lag = float(getattr(self.b, 'tracking_lag_s', 0.0) or 0.0)
        lag_steps = tracking_lag / self.b.control_dt
        decay = math.exp(-self.b.control_dt / tracking_lag) if tracking_lag > 0 else 0.
        recent = {a: 0. for a in previous}  # commanded increment, held with the lag's decay
        self.last_feedback['phase'] = 'motion'
        for q in qs:
            self._step(q, commands, group)
            if hasattr(self, '_group_cost'):
                self._group_cost['motion_steps'] += 1
            actual = self.b.joints()
            increments = {a: float(np.max(abs(np.asarray(q[a])-np.asarray(previous[a])))) for a in actual}
            recent = {a: max(increments[a], decay*recent.get(a, 0.)) for a in actual}
            allowance = lag_steps*max(recent.values(), default=0.)  # the platform's own tracking lag (0 on ARX)
            lag = max(np.max(abs(actual[a]-q[a])) for a in actual)
            lag_count = lag_count + 1 if lag > .2 + allowance else 0
            self.trace({'event': 'control_step', 'sim_time_s': self.b.sim_time(),
                        'target_joints': q, 'actual_joints': actual,
                        'commanded_grippers': self.b.gripper_commands(), 'max_joint_error_rad': lag})
            previous = q
            if lag > .5 + allowance or lag_count >= 3:
                raise Replan('joint tracking deviation; fresh observation required')
        # A short measured convergence phase; stop once arrived or once the arm has come to rest.
        self.last_feedback['phase'] = 'convergence'
        best = {a: (float(np.linalg.norm(self.b.pose(a)[0]-goals[a][0])), math.degrees(angle(self.b.pose(a)[1], goals[a][1])))
                for a in active}
        stalled = 0
        for _ in range(CONVERGE_MAX_STEPS):
            if all(best[a][0] <= CONVERGE_ARRIVED_M and best[a][1] <= CONVERGE_ARRIVED_DEG for a in active):
                break
            if not qs:
                break
            self._step(qs[-1], commands, group)
            if hasattr(self, '_group_cost'):
                self._group_cost['convergence_steps'] = self._group_cost.get('convergence_steps', 0) + 1
            errors = {a: (float(np.linalg.norm(self.b.pose(a)[0]-goals[a][0])), math.degrees(angle(self.b.pose(a)[1], goals[a][1])))
                      for a in active}
            improved = any(best[a][0]-errors[a][0] >= CONVERGE_PROGRESS_M or best[a][1]-errors[a][1] >= CONVERGE_PROGRESS_DEG
                           for a in active)
            best = {a: (min(best[a][0], errors[a][0]), min(best[a][1], errors[a][1])) for a in active}
            stalled = 0 if improved else stalled + 1
            if stalled >= CONVERGE_STALL_STEPS:
                break
        accept_m = float(getattr(self.b, 'arrival_tolerance_m', CONVERGE_ACCEPT_M) or CONVERGE_ACCEPT_M)
        for a in active:
            p, r = self.b.pose(a)
            if np.linalg.norm(p-goals[a][0]) > accept_m or angle(r, goals[a][1]) > math.radians(CONVERGE_ACCEPT_DEG):
                raise Replan('arrival mismatch; after-arrival gripper commands cancelled')
        self.last_feedback['phase'] = 'after_gripper'
        self._grippers(group, 'after')
        self.last_feedback['phase'] = 'finished'
        self.group_count += 1
        self.trace({'event': 'group_completed', 'group': self.group_count-1})

    def execute(self, plan, checkpoint=None):
        """Execute one group, or two with an obligatory fail-closed visual gate."""
        plan = deepcopy(plan)
        validate_plan(plan)  # Validate the entire queue before any planning or motion.
        if hasattr(self.b, 'set_scene'):
            self.b.set_scene(plan.get('scene'))
        self.last_replan = None
        self.last_feedback = None
        self._active_goals = {}
        self._plan_costs = []
        failing = None
        try:
            if len(plan['groups']) == 2 and not callable(checkpoint):
                raise Replan('two groups require a checkpoint reviewer; no motion executed')
            for i, group in enumerate(plan['groups']):
                self.deadline_check()
                if self.b.ended():
                    raise Ended()
                failing = group
                self.execute_group(group)
                if i + 1 == len(plan['groups']):
                    continue
                self.deadline_check()
                if self.b.ended():
                    raise Ended()
                self.last_feedback['phase'] = 'checkpoint'
                self.trace({'event': 'checkpoint_started', 'plan_group_index': i})
                try:
                    # Reviewers may only approve/reject; they cannot rewrite pending targets.
                    verdict = validate_decision(checkpoint(i, deepcopy(group), deepcopy(plan['groups'][i+1:])))
                except (Ended, StopExecution):
                    raise
                except Exception as exc:
                    # Recheck lifecycle limits before treating reviewer failure as a replan.
                    self.deadline_check()
                    raise Replan('checkpoint unavailable or invalid: '+str(exc)) from exc
                self.deadline_check()
                if self.b.ended():
                    raise Ended()
                self.trace({'event': 'checkpoint_decision', 'plan_group_index': i, **verdict})
                self.last_feedback['checkpoint'] = deepcopy(verdict)
                if verdict['decision'] != 'CONTINUE':
                    raise Replan('checkpoint: '+verdict['reason'])
                # Group two is compiled only now, from the acknowledged post-group-one state.
        except Replan as e:
            reason = str(e)
            # An orientation out of reach comes back with the orientations that reach the same grasp point.
            alternatives = reachable_instead(self.b, failing, reason)
            if UNREACHABLE.match(reason):
                reason += explain(alternatives)
            self.last_replan = reason
            if self.last_feedback is None:
                self.last_feedback = {'group_index': self.group_count, 'arrival': {}, 'gripper_events': [],
                                      'path_diagnostics': {}, 'executed_steps': 0, 'phase': 'group_precheck'}
            self.last_feedback.update(status='replan', reason=reason)
            if alternatives:
                self.last_feedback['reachable_instead'] = alternatives
            self.last_feedback.setdefault('failure_phase', self.last_feedback['phase'])
            self.b.hold_current()
            self.trace({'event': 'plan_cancelled', 'reason': reason})
            self.last_feedback['plan_step_cost'] = self.plan_step_cost()
            # Feedback describes measured execution only; the interrupted target is not resumed.
            return 'REPLAN'
        self.last_feedback['plan_step_cost'] = self.plan_step_cost()
        return 'COMPLETE'

    #: Backend attributes a planning pass writes; a dry run puts them back.
    _PLANNING_STATE = ('_collision_ranges', 'collision_context', 'last_collision', 'path_diagnostics', '_path_searches')

    def dry_run(self, plan):
        """Plan the first group of ``plan`` from the current state without sending any action.

        Returns ``{'ok': True, 'motion_steps', 'gripper_steps', 'total_steps', ...}`` or ``{'ok': False, 'reason'}``
        with the same reason a submission would be refused with. Only the first group is checked: a second one
        starts from the state the first leaves behind. The executor's feedback and the backend's planning state
        are restored, so the next observation still reports the last executed plan.
        """
        plan = deepcopy(plan)
        validate_plan(plan)
        if hasattr(self.b, 'set_scene'):
            self.b.set_scene(plan.get('scene'))
        group = plan['groups'][0]
        saved = (self.last_feedback, getattr(self, 'last_timing', None), self._active_goals,
                 getattr(self, '_group_cost', None))
        missing = object()
        backend_saved = {k: getattr(self.b, k, missing) for k in self._PLANNING_STATE}
        self.last_feedback = {'group_index': self.group_count, 'status': 'dry_run', 'phase': 'planning',
                              'executed_steps': 0, 'arrival': {}, 'gripper_events': [], 'path_diagnostics': {}}
        self.last_timing = {}
        try:
            active, _, qs = self._prepare(group)
            grip = self._gripper_step_budget(group)
            result = {'ok': True, 'checked_group': 0, 'groups_in_plan': len(plan['groups']), 'active_arms': list(active),
                      'motion_steps': len(qs), 'gripper_steps': grip, 'total_steps': len(qs) + grip,
                      'note': 'planned from the current state; nothing moved. Arrival settling may add a few steps.'}
            if len(plan['groups']) > 1:
                result['note'] += ' The second group is not checked: it starts where the first one ends.'
            return result
        except Replan as exc:
            reason = str(exc)
            alternatives = reachable_instead(self.b, group, reason)
            if UNREACHABLE.match(reason):
                reason += explain(alternatives)
            result = {'ok': False, 'checked_group': 0, 'reason': reason}
            if alternatives:
                result['reachable_instead'] = alternatives
            if getattr(exc, 'collision', None) is not None:
                result['collision'] = deepcopy(exc.collision)
            return result
        finally:
            self.last_feedback, self.last_timing, self._active_goals = saved[0], saved[1], saved[2]
            if saved[3] is not None:
                self._group_cost = saved[3]
            for key, value in backend_saved.items():
                if value is missing:
                    if hasattr(self.b, key):
                        try:
                            delattr(self.b, key)
                        except AttributeError:
                            pass
                else:
                    setattr(self.b, key, value)
