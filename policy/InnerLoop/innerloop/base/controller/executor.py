# Copyright 2026 Qoo Tech (Q0-Preview) and RPent-RSI contributors.
# Licensed under the Apache License, Version 2.0; see third_party/LICENSE.Q0-Preview.Apache-2.0.
# Derived from Q0-Preview XPolicyLab/policy/Q0_Preview/controller/executor.py.
# Changes: package paths; each plan reports its control-step cost by kind (plan_step_cost in the feedback);
# widening gripper commands ramp twice as fast as narrowing ones; the convergence hold after a motion stops as
# soon as the measured pose stops approaching the goal (and may run longer while it still approaches);
# each gripper event reports the finger gap and possession measured from the wrist image after settling;
# reflexes that need no planning round: a guarded arm (until_contact) stops where contact holds it back and its
# after-motion gripper command still runs; a move stops when the hand carrying an object reads empty; a pending
# second group is dropped when the first group's grasp closed empty; dry_run plans a group without moving
# (feasibility and step cost for robot.check in the planner's code); the arms present, the tracking lag and the
# arrival tolerance are the robot body's (unchanged on the ARX X5).
"""Synchronous dual-arm executor, independent of API and simulator implementation."""
from __future__ import annotations
import math
from copy import deepcopy
import time
import numpy as np
from scipy.spatial.transform import Rotation
from ..protocol import ARMS, MAX_GROUP_SECONDS, contact_error, validate_plan, validate_decision
from .reach import UNREACHABLE, explain, reachable_instead
from .robot_geometry import gripper_for_gap, jaw_gap_mm
from ..gripper_gap import GAP_TOLERANCE_MM, event_text

GRIPPER_COMMAND_STEP = .15
#: Widening (opening) moves the pads away from any contact, so it ramps twice as fast as narrowing; the settle
#: steps after an event are unchanged.
GRIPPER_WIDEN_STEP = .30
GRIPPER_SETTLE_STEPS = 2
GRIPPER_CLOSE_SETTLE_STEPS = 6
GRIPPER_EPS = 1e-5
#: Convergence hold after a motion: stop when arrived (3 mm / 3 deg), or when the measured pose has not come closer by
#: CONVERGE_PROGRESS for CONVERGE_STALL_STEPS steps in a row (waiting longer does not help a blocked or settled arm),
#: or after CONVERGE_MAX_STEPS. The arrival test that cancels after-motion gripper commands (5 mm / 5 deg) is unchanged.
CONVERGE_ARRIVED_M, CONVERGE_ARRIVED_DEG = .003, 3.
CONVERGE_ACCEPT_M, CONVERGE_ACCEPT_DEG = .005, 5.
CONVERGE_PROGRESS_M, CONVERGE_PROGRESS_DEG = .0002, .1  # a slow but steady arm keeps its hold
CONVERGE_STALL_STEPS = 2
CONVERGE_MAX_STEPS = 24
#: Contact during a guarded move (until_contact). The arm counts as held back at a step when its joint error
#: exceeds a floor and a share of that step's commanded joint increment; CONTACT_STEPS such steps in a row are
#: contact. In free motion the error is about 0.14 of the commanded increment (56,078 logged steps, 99th
#: percentile 0.68); an arm that is stopped falls a whole increment further behind at every step.
CONTACT_LAG_FLOOR_RAD = .002
CONTACT_LAG_RATIO = .6
CONTACT_STEPS = 2
#: On an arm whose position control trails the command (the body's tracking_lag_s; RoboVoLo's Franka: a joint at
#: 1.8 rad/s lags 0.23 rad and more), both the contact test and the tracking check (0.2 rad for three steps, or 0.5 rad)
#: first add the lag that the recent commanded speed explains: tracking_lag_s / control_dt times the commanded
#: increment, held with that lag's decay when the command slows. Zero on the ARX X5: the checks are unchanged.
#: After contact the arm is commanded to where it is for this many steps, so that it stops pushing.
CONTACT_RELAX_STEPS = 1
#: A carried object counts as lost when its hand reads empty at LOST_CHECKS checks in a row during a move; a check
#: runs every LOST_CHECK_EVERY motion steps. A hand whose fingers stopped less than THIN_HELD_MM apart is not
#: watched: an object that thin reads like an empty hand. On an arm that trails its command (tracking_lag_s > 0) a
#: good part of the motion happens in the convergence hold after the last commanded step, so the watch goes on there
#: (RoboVoLo's scripted probe, 2026-11-13: a banana slipped out during a 6-step lift and the hand read empty only
#: after it; with the ARX X5 the hold is a few still steps and stays unwatched, as before).
LOST_CHECKS = 2
LOST_CHECK_EVERY = 2
THIN_HELD_MM = 3.


def execution_limits(arrival_tolerance_m=CONVERGE_ACCEPT_M):
    from .motion import GUARD_MAX_TRAVEL_M, GUARD_SPEED_M_S, JOINT_SPEED_RAD_S, START_STOP_RAMP_S
    return {'joint_speed_rad_s': JOINT_SPEED_RAD_S,
            'controller': 'ramped', 'endpoint_ramp_s': START_STOP_RAMP_S,
            'max_group_sim_seconds': MAX_GROUP_SECONDS,
            'gripper_command_delta_per_step': GRIPPER_COMMAND_STEP,
            'gripper_widen_delta_per_step': GRIPPER_WIDEN_STEP, 'gripper_settle_steps': GRIPPER_SETTLE_STEPS,
            'convergence': {'arrived_mm': CONVERGE_ARRIVED_M*1000, 'arrived_deg': CONVERGE_ARRIVED_DEG,
                            'cancel_beyond_mm': float(arrival_tolerance_m)*1000, 'cancel_beyond_deg': CONVERGE_ACCEPT_DEG,
                            'stall_steps': CONVERGE_STALL_STEPS, 'max_steps': CONVERGE_MAX_STEPS},
            'gripper_close_settle_steps': GRIPPER_CLOSE_SETTLE_STEPS,
            'until_contact': {'grasp_point_speed_m_s': GUARD_SPEED_M_S, 'max_travel_m': GUARD_MAX_TRAVEL_M,
                              'held_back_steps': CONTACT_STEPS},
            'timing_note': 'One joint-speed cap: 2 rad/s, with 0.12 s startup and stopping ramps. Ramp time is included in the control-step budget. Positive duration_s may lengthen playback. No-op motion consumes zero steps.'}


class Replan(RuntimeError):
    """Stop the current action; obtain fresh observations before planning again."""


class StopExecution(RuntimeError):
    """A policy lifecycle/budget stop, including during a visual review."""


class StepBudgetExhausted(StopExecution):
    """All configured task action steps have been acknowledged."""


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
        # A new narrowing command gets a short stationary hold before any next move.
        # This is time to settle, not evidence that an object was grasped.
        return (GRIPPER_CLOSE_SETTLE_STEPS if any(goals[a] < starts[a]-GRIPPER_EPS for a in goals)
                else GRIPPER_SETTLE_STEPS)

    @staticmethod
    def _ramp_lengths(starts, goals):
        """Ramp steps of the narrowing arms (shared) and of the widening arms (shared, twice as fast)."""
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
        changed=[a for a in goals if goals[a]!=starts[a]]
        for _ in range(settle_steps):
            self._step(q, goals, group)
        if hasattr(self.b, 'gripper_estimates'):
            self.b.held_width_mm = new_widths
        measure = getattr(self.b, 'measured_grippers', None)
        grasp_gaps = getattr(self.b, 'grasp_gap_mm', None)
        if grasp_gaps is not None:
            for a in changed:  # a new gripper command ends the reference of the earlier grasp
                grasp_gaps[a] = None
        measured = measure() if measure is not None else {}
        if grasp_gaps is not None:
            for a in changed:
                m = measured.get(a) or {}
                if m.get('possession') == 'holding' and m.get('measured_gap_mm') is not None:
                    grasp_gaps[a] = float(m['measured_gap_mm'])
        events = []
        for a in changed:
            m = measured.get(a)
            event = {'arm':a, 'when':when, 'settle_steps':settle_steps, 'commanded_gap_mm':jaw_gap_mm(goals[a])}
            if m is None:
                event['feedback_semantics'] = 'command only; no wrist-image measurement'
            else:
                event.update(measured_gap_mm=m['measured_gap_mm'], fingers_at_command=m['fingers_at_command'],
                             possession=m['possession'], possession_basis=m['possession_basis'],
                             **({'off_centre_mm': m['off_centre_mm']} if m.get('off_centre_mm') is not None else {}),
                             result=event_text(starts[a], goals[a], jaw_gap_mm(goals[a]), m),
                             feedback_semantics='measured from the wrist image after the settle steps')
            events.append(event)
        if self.last_feedback is not None:
            self.last_feedback['gripper_events'].extend(events)
        self.trace({'event':'gripper','when':when,'command':goals,'settle_steps':settle_steps,
                    'measured':{e['arm']: {k: e.get(k) for k in ('measured_gap_mm', 'possession', 'result')} for e in events}})

    def _arrival_errors(self, active, goals):
        errors = {}
        for a in active:
            p, r = self.b.pose(a)
            errors[a] = (float(np.linalg.norm(p-goals[a][0])), math.degrees(angle(r, goals[a][1])))
        return errors

    def _converge(self, active, goals, qs, commands, group, watch=None):
        """Hold the final joint target while the measured pose still approaches the goal; returns what happened.
        ``watch(k)`` runs after the k-th held step (the carried-object watch of a trailing arm)."""
        limit = min(CONVERGE_MAX_STEPS, max(0, self.b.remaining_steps()-self._gripper_step_budget(group)))
        errors = self._arrival_errors(active, goals)
        best = dict(errors)
        steps = stalled = 0
        while True:
            if all(e[0] <= CONVERGE_ARRIVED_M and e[1] <= CONVERGE_ARRIVED_DEG for e in errors.values()):
                stop = 'arrived'
                break
            if not qs:
                stop = 'no_motion'
                break
            if steps >= limit:
                stop = 'limit'
                break
            self._step(qs[-1], commands, group)
            steps += 1
            if hasattr(self, '_group_cost'):
                self._group_cost['convergence_steps'] = self._group_cost.get('convergence_steps', 0) + 1
            if watch is not None:
                watch(steps)
            errors = self._arrival_errors(active, goals)
            improved = any(best[a][0]-errors[a][0] >= CONVERGE_PROGRESS_M or best[a][1]-errors[a][1] >= CONVERGE_PROGRESS_DEG
                           for a in active)
            best = {a: (min(best[a][0], errors[a][0]), min(best[a][1], errors[a][1])) for a in active}
            stalled = 0 if improved else stalled + 1
            if stalled >= CONVERGE_STALL_STEPS:
                stop = 'stalled'
                break
        record = {'steps': steps, 'stop': stop,
                  'errors': {a: {'position_error_mm': e[0]*1000, 'orientation_error_deg': e[1]} for a, e in errors.items()}}
        if self.last_feedback is not None:
            self.last_feedback['convergence'] = record
        return record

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
        self._active_goals={}
        self.last_timing={}
        self.b.path_diagnostics={}
        if hasattr(self.b, 'last_collision'):
            self.b.last_collision = None
        self.last_feedback={'group_index':self.group_count,'status':'planning',
                            'phase':'planning','executed_steps':0,
                            'arrival':{},'gripper_events':[], 'path_diagnostics':{}}
        self._group_cost = {'arms': group['active_arms'], 'planned_motion_steps': 0, 'motion_steps': 0,
                            'automatic_motion_steps': 0}
        try:
            self._execute_group(group)
            self.last_feedback['status']='complete'
        except Replan as exc:
            self.last_feedback.update(status='replan',reason=str(exc),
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
        self.last_feedback['sim_time_s']=self.b.sim_time()
        for a,(goal_p,goal_r) in self._active_goals.items():
            p,r=self.b.pose(a)
            delta=np.asarray(goal_p)-p
            self.last_feedback['arrival'][a]={
                'remaining_translation_world_m':delta.tolist(),
                'position_error_mm':float(np.linalg.norm(delta))*1000,
                'orientation_error_deg':math.degrees(angle(r,goal_r))}

    def _watched_hands(self, active_or_all=None):
        """Arms that carry an object the wrist image can keep an eye on: possession measured as holding, the
        fingers stopped at least THIN_HELD_MM apart."""
        measure = getattr(self.b, 'measured_grippers', None)
        if measure is None:
            return []
        measured = measure()
        return [a for a in (active_or_all or getattr(self.b, 'arms', ARMS))
                if (measured.get(a) or {}).get('possession') == 'holding'
                and ((measured.get(a) or {}).get('measured_gap_mm') or 0.) >= THIN_HELD_MM]

    def _check_held(self, watched, empty_checks, index, total):
        """Stop the move when a watched hand reads empty LOST_CHECKS times in a row: its object was lost."""
        measured = self.b.measured_grippers()
        for a in watched:
            state = measured.get(a) or {}
            empty_checks[a] = empty_checks[a] + 1 if state.get('possession') == 'empty' else 0
            if empty_checks[a] >= LOST_CHECKS:
                p, _ = self.b.pose(a)
                self.last_feedback['lost'] = {'arm': a, 'at_motion_step': index, 'of_motion_steps': total,
                                              'grasp_point': np.asarray(p, float).tolist(),
                                              'measured_gap_mm': state.get('measured_gap_mm'),
                                              'note': 'the hand read empty during the move; the object left the '
                                                      'fingers at or before this point'}
                self.trace({'event': 'object_lost', **self.last_feedback['lost']})
                held = (getattr(self.b, 'grasp_gap_mm', None) or {}).get(a)
                was = '' if held is None else f' (its fingers had stopped at {held:.1f} mm)'
                raise Replan(f'{a} hand reads empty during the move{was}: the carried object was lost, unless what '
                             f'is still between the fingers is thinner than about {GAP_TOLERANCE_MM:.1f} mm (the wrist '
                             f'image tells); motion stopped after {index} of {total} steps')

    def _missed_grasps(self, group):
        """Arms whose after-motion close was meant to grasp (held_width_mm above zero) and measured empty."""
        missed = []
        for event in (self.last_feedback or {}).get('gripper_events', []):
            command = group['grippers'][event['arm']]
            if (event.get('when') == 'after' and command['when'] == 'after'
                    and command['command'] in ('close', 'width') and (command.get('held_width_mm') or 0.) > 0.
                    and event.get('possession') == 'empty'):
                missed.append(event['arm'])
        return missed

    def _execute_group(self, group):
        active, goals, qs = self._prepare(group)
        self._active_goals=goals
        timing = self.last_timing or {}
        unramped, ramp = float(timing.get('unramped_minimum_motion_s', 0.0)), float(timing.get('endpoint_ramp_s', 0.0))
        guard_s = float(timing.get('guard_seconds', 0.0))
        if hasattr(self, '_group_cost'):
            self._group_cost['planned_motion_steps'] = len(qs)
            # A guarded move's slow travel is its automatic timing, not time added by duration_s.
            self._group_cost['automatic_motion_steps'] = (
                math.ceil(max(unramped + ramp, 2 * ramp, guard_s + ramp if guard_s else 0.) / self.b.control_dt - 1e-10)
                if unramped > 1e-12 else 0)
        self.last_feedback['status']='executing'
        if 'sampled_contact_point_speed_m_s' in self.last_timing:
            self.last_feedback['sampled_contact_point_speed_m_s']=self.last_timing['sampled_contact_point_speed_m_s']
        self.last_feedback['path_diagnostics'] = self.last_timing.get('path_diagnostics', {})
        self.trace({'event': 'group_started', 'group': self.group_count,
                    'requested': group, 'planned_motion_steps': len(qs), 'timing': self.last_timing})
        self.last_feedback['phase']='before_gripper'
        self._grippers(group, 'before')
        commands = self.b.gripper_commands()
        guarded = [a for a in active if group[a].get('until_contact')]
        watched = self._watched_hands() if qs else []
        contact, held_back, empty_checks = {}, {a: 0 for a in guarded}, {a: 0 for a in watched}
        previous = self.b.joints()
        lag_count = 0
        tracking_lag = float(getattr(self.b, 'tracking_lag_s', 0.0) or 0.0)
        lag_steps = tracking_lag / self.b.control_dt
        decay = math.exp(-self.b.control_dt / tracking_lag) if tracking_lag > 0 else 0.
        recent = {a: 0. for a in previous}  # commanded increment, held with the lag's decay
        self.last_feedback['phase']='motion'
        for index, q in enumerate(qs, 1):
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
            for a in guarded:
                commanded = increments[a]
                error = float(np.max(abs(np.asarray(actual[a])-np.asarray(q[a]))))
                held_back[a] = held_back[a] + 1 if error > max(CONTACT_LAG_FLOOR_RAD, CONTACT_LAG_RATIO*commanded
                                                               + lag_steps*recent[a]) else 0
                if held_back[a] >= CONTACT_STEPS:
                    contact[a] = {'met': True, 'during': 'motion', 'at_motion_step': index, 'of_motion_steps': len(qs)}
            previous = q
            if contact:
                break
            if lag > .5 + allowance or lag_count >= 3:
                raise Replan('joint tracking deviation; fresh observation required')
            if watched and index % LOST_CHECK_EVERY == 0:
                self._check_held(watched, empty_checks, index, len(qs))
        # How far from its target an arm may end (the body's; 5 mm on the ARX X5, 10 mm on RoboVoLo's soft Franka).
        accept_m = float(getattr(self.b, 'arrival_tolerance_m', CONVERGE_ACCEPT_M) or CONVERGE_ACCEPT_M)
        if not contact:
            # A measured convergence phase: do not release while still tracking.
            self.last_feedback['phase']='convergence'
            watch = None
            if watched and tracking_lag > 0:
                def watch(k):
                    if (len(qs) + k) % LOST_CHECK_EVERY == 0:
                        self._check_held(watched, empty_checks, len(qs) + k, len(qs))
            record = self._converge(active, goals, qs, commands, group, watch)
            for a in guarded:
                error = record['errors'].get(a) or {}
                if record['stop'] in ('stalled', 'limit') and (
                        error.get('position_error_mm', 0.) > accept_m*1000
                        or error.get('orientation_error_deg', 0.) > CONVERGE_ACCEPT_DEG):
                    # The hold could not bring a guarded arm to its target: contact stopped it at the very end.
                    contact[a] = {'met': True, 'during': 'arrival', 'at_motion_step': len(qs), 'of_motion_steps': len(qs)}
        if contact:
            self.last_feedback['phase']='contact'
            for _ in range(min(CONTACT_RELAX_STEPS, max(0, self.b.remaining_steps()-self._gripper_step_budget(group)))):
                self._step(self.b.joints(), commands, group)  # command the measured joints: stop pushing
                if hasattr(self, '_group_cost'):
                    self._group_cost['convergence_steps'] = self._group_cost.get('convergence_steps', 0) + 1
        for a in guarded:
            p, _ = self.b.pose(a)
            info = contact.get(a) or {'met': False, 'note': 'the target was reached without contact'}
            if info['met']:
                info.update(grasp_point=np.asarray(p, float).tolist(),
                            stopped_short_mm=float(np.linalg.norm(np.asarray(p, float)-goals[a][0]))*1000,
                            note='contact held the arm back here; grasp_point is where it stopped')
            self.last_feedback.setdefault('contact', {})[a] = info
            self.trace({'event': 'contact', 'arm': a, **info})
        for a in active:
            if (contact.get(a) or {}).get('met'):
                continue  # stopping at contact is this arm's expected end
            p, r = self.b.pose(a)
            if (np.linalg.norm(p-goals[a][0]) > accept_m
                    or angle(r, goals[a][1]) > math.radians(CONVERGE_ACCEPT_DEG)):
                raise Replan('arrival mismatch; after-arrival gripper commands cancelled')
        self.last_feedback['phase']='after_gripper'
        self._grippers(group, 'after')
        missed = self._missed_grasps(group)
        if missed:
            self.last_feedback['grasp_missed'] = missed
        self.last_feedback['phase']='finished'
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
            minimum = self.minimum_queue_steps(plan['groups'])
            remaining = self.b.remaining_steps()
            self.trace({'event': 'group_budget_check', 'minimum_steps': minimum, 'remaining_steps': remaining, 'groups': len(plan['groups'])})
            if minimum > remaining:
                raise Replan(f'action plan needs at least {minimum} environment steps; only {remaining} remain. '
                             'No motion executed. Choose a smaller next action within the remaining budget. '
                             'Keep normal motion timing and necessary settling.')
            for i, group in enumerate(plan['groups']):
                self.deadline_check()
                if self.b.ended():
                    raise Ended()
                failing = group
                self.execute_group(group)
                if i + 1 == len(plan['groups']):
                    continue
                if self.last_feedback.get('grasp_missed'):
                    # The first group's grasp closed empty: what was planned next assumed a held object.
                    raise Replan(' and '.join(self.last_feedback['grasp_missed']) + ' closed empty: the grasp missed '
                                 f'(or the thing is thinner than about {GAP_TOLERANCE_MM:.1f} mm: the wrist image tells); '
                                 'the pending group was not executed')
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
                self.last_feedback={'group_index':self.group_count,'arrival':{},'gripper_events':[],
                                    'path_diagnostics':{},'executed_steps':0,'phase':'group_precheck'}
            self.last_feedback.update(status='replan',reason=reason)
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
        remaining = self.b.remaining_steps()
        try:
            minimum = self.minimum_queue_steps(plan['groups'])
            if minimum > remaining:
                return {'ok': False, 'reason': f'the plan needs at least {minimum} control steps; only {remaining} remain'}
            active, _, qs = self._prepare(group)
            grip = self._gripper_step_budget(group)
            timing = self.last_timing or {}
            result = {'ok': True, 'checked_group': 0, 'groups_in_plan': len(plan['groups']), 'active_arms': list(active),
                      'motion_steps': len(qs), 'gripper_steps': grip, 'total_steps': len(qs) + grip,
                      'control_steps_remaining': remaining,
                      'note': 'planned from the current state; nothing moved. Arrival settling may add a few steps.'}
            if timing.get('guarded_arms'):
                result['until_contact'] = {'arms': timing['guarded_arms'], 'travel_m': timing.get('guard_travel_m'),
                                           'note': 'steps if no contact is met; contact ends the move earlier'}
            if len(plan['groups']) > 1:
                result['note'] += ' The second group is not checked: it starts where the first one ends.'
            return result
        except Replan as exc:
            reason = str(exc)
            alternatives = reachable_instead(self.b, group, reason)
            if UNREACHABLE.match(reason):
                reason += explain(alternatives)
            result = {'ok': False, 'checked_group': 0, 'reason': reason, 'control_steps_remaining': remaining}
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

    def minimum_group_steps(self, group):
        """Pre-IK lower bound from explicit duration and gripper events.

        Joint travel is unknown until planning. Trajectory budgeting checks the
        resulting path before execution.
        """
        return max(0, math.ceil(group['duration_s']/self.b.control_dt)) + self._gripper_step_budget(group)

    def minimum_queue_steps(self, groups):
        """Lower bound for the whole plan, carrying commanded jaws between groups."""
        starts, steps = self.b.gripper_commands().copy(), 0
        for group in groups:
            steps += max(0, math.ceil(group['duration_s']/self.b.control_dt))
            for when in ('before', 'after'):
                goals = self._gripper_targets(group, when, starts)
                steps += self._gripper_event_steps(starts, goals)
                starts = goals
        return steps
