"""Dry-run plan check (task.check_plan): would the controller accept these groups, and how many steps would they use?

Runs inside the policy process, in the Episode's planning wait loop (the robot is idle then). It compiles each group
with the same compile_motion the executor uses, on a read-only view of the backend, so it returns the same
refusals ("not reachable", "rotation detour", "sweeps over 12 cm", inter-arm clearance) without any
motion. A second group is compiled from the first group's planned final joints and gripper commands. It cannot
predict contact, arrival mismatch or tracking deviation during execution.
"""
from __future__ import annotations
import copy
import json
import math
import time
from pathlib import Path

from ..controller.executor import Executor, Replan
from .protocol import validate_plan, ContractError, ARMS
from .io_utils import atomic

CONVERGENCE_STEPS_MAX = 12  # executor: up to 12 convergence steps after the motion


class _View:
    """Backend view whose joints/pose/gripper commands can be overridden (the state after a planned group).
    Attribute writes stay on the view, so compile-time bookkeeping never leaks into the live backend."""

    def __init__(self, backend, joints=None, grippers=None, steps_used=0):
        object.__setattr__(self, '_b', backend)
        object.__setattr__(self, '_q', joints)
        object.__setattr__(self, '_g', grippers)
        object.__setattr__(self, '_extra_steps', steps_used)

    def __getattr__(self, name):
        return getattr(self._b, name)

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)

    def joints(self):
        return {a: v.copy() for a, v in self._q.items()} if self._q is not None else self._b.joints()

    def pose(self, arm):
        return self._b.fk(arm, self._q[arm]) if self._q is not None else self._b.pose(arm)

    def gripper_commands(self):
        return dict(self._g) if self._g is not None else self._b.gripper_commands()

    def remaining_steps(self):
        return max(0, self._b.remaining_steps() - self._extra_steps)


_SAVE = ('_collision_ranges', 'collision_context', 'last_collision', 'path_diagnostics', 'held_width_mm')


def check_groups(backend, groups):
    """[{'index', 'ok', 'rejection', 'motion_steps', 'gripper_steps', 'max_convergence_steps', 'path'}], totals."""
    saved = {k: copy.copy(getattr(backend, k, None)) for k in _SAVE}
    searches = dict(getattr(backend, '_path_searches', {}) or {})
    out, used, q, g = [], 0, None, None
    try:
        for i, group in enumerate(groups):
            view = _View(backend, q, g, used)
            ex = Executor(view)
            ex.last_feedback = {'group_index': i, 'status': 'planning', 'phase': 'planning', 'executed_steps': 0,
                                'arrival': {}, 'gripper_events': [], 'path_diagnostics': {}}
            ex.last_timing = {}
            rec = {'index': i}
            t0 = time.monotonic()
            try:
                active, goals, qs = ex._prepare(group)
                grip = ex._gripper_step_budget(group)
                rec.update(ok=True, rejection=None, motion_steps=len(qs), gripper_steps=grip,
                           max_convergence_steps=CONVERGENCE_STEPS_MAX if qs else 0)
                diag = (ex.last_timing or {}).get('path_diagnostics') or {}
                rec['path'] = {a: {k: d.get(k) for k in ('requested_rotation_deg', 'path_rotation_deg', 'rotation_budget_deg', 'grasp_sweep_m',
                                                           'max_joint_excursion_deg') if k in d} for a, d in diag.items()}
                if (ex.last_timing or {}).get('expected_contact_end_speed_m_s'):
                    rec['expect_contact_end_speed_m_s'] = ex.last_timing['expected_contact_end_speed_m_s']
                used += len(qs) + grip
                q = qs[-1] if qs else view.joints()
                after = ex._gripper_targets(group, 'after', ex._gripper_targets(group, 'before', view.gripper_commands()))
                g = after
            except Replan as exc:
                rec.update(ok=False, rejection=str(exc))
                out.append(rec | {'seconds': round(time.monotonic() - t0, 2)})
                break
            out.append(rec | {'seconds': round(time.monotonic() - t0, 2)})
    finally:
        for k, v in saved.items():
            if hasattr(backend, k):
                setattr(backend, k, v)
        if hasattr(backend, '_path_searches'):
            backend._path_searches = searches
    return out, used


def serve(backend, root: Path, trace=lambda e: None):
    """Answer pending <root>/plan_check/req/*.json (written by the runner's broker). Never raises."""
    base = Path(root) / 'plan_check'
    req_dir, resp_dir = base / 'req', base / 'resp'
    if not req_dir.is_dir():
        return
    for f in sorted(req_dir.glob('*.json')):
        rid = f.stem
        try:
            raw = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        f.unlink(missing_ok=True)
        t0 = time.time()
        try:
            groups = raw.get('groups')
            plan = {'groups': copy.deepcopy(groups)}
            if isinstance(groups, list) and len(groups) == 2:  # the checkpoint fields are not what is being checked
                plan['groups'][0].setdefault('checkpoint', True)
                plan['groups'][0].setdefault('expectation', 'plan check')
            validate_plan(plan)
            results, used = check_groups(backend, plan['groups'])
            ok = all(r['ok'] for r in results) and len(results) == len(plan['groups'])
            conv = sum(r.get('max_convergence_steps', 0) for r in results)
            resp = {'ok': ok, 'groups': results, 'steps_motion_and_gripper': used,
                    'steps_upper_with_convergence': used + conv,
                    'note': 'Same refusals as on submit; no motion happened. Contact, arrival mismatch and '
                            'tracking deviation during execution are not predicted.'}
        except ContractError as exc:
            resp = {'ok': False, 'error': 'invalid groups: ' + str(exc)[:300]}
        except Exception as exc:  # noqa: BLE001 - a check must never break the episode
            resp = {'ok': False, 'error': f'{type(exc).__name__}: {exc}'[:300]}
        resp['seconds'] = round(time.time() - t0, 2)
        resp_dir.mkdir(parents=True, exist_ok=True)
        atomic(resp_dir / f'{rid}.json', resp)
        trace({'event': 'plan_check', 'id': rid, 'ok': resp.get('ok'), 'seconds': resp['seconds'],
               'rejection': next((r.get('rejection') for r in resp.get('groups', []) if not r.get('ok')), resp.get('error'))})
