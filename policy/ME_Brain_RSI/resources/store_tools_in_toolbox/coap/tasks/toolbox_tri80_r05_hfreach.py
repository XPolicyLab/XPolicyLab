"Combine toolbox seating and return-home motions with reach-aware placement."
import copy

import numpy as np

from coap.tasks.toolbox_support import _lift
from coap.tasks import toolbox_tri80_r01_plierfirst as pf
from coap.tasks import toolbox_tri80_r02_dualham as dh
from coap.tasks import toolbox_tri80_r03_hamseat as hs
from coap.tasks import toolbox_tri80_r04_homefix as hf

CONFIG = copy.deepcopy(hs.CONFIG)
CONFIG['local_x'] = dict(CONFIG['local_x'], wrench=-0.011)
REACH = {'lifts': (0.19, 0.16, 0.13, 0.10), 'max_joint_step': 0.6}
RELEASE = {'target_drop': 0.0, 'lower1': 16, 'lower2': 22, 'settle': 6, 'open': 12, 'open_hold': 0,
           'retreat_rise': 0.07, 'retreat': 16}


def local_x(name):
    return CONFIG['local_x'].get(name, pf.LOCAL_X[name])


def carry_high(grasp, target, lift):
    high = np.asarray(target, float).copy()
    high[2] = max(float(target[2]) + 0.06, float(grasp[2]) + lift)
    return high


def choose_lift(px, arm, grasp, target, quat):
    """First carry height whose full planned hammer path has no IK branch jump."""
    ctx = px._ctx
    joints = px._measured()
    options = []
    for lift in REACH['lifts']:
        goals = [(_lift(grasp, 0.06), quat), (_lift(grasp, lift), quat), (carry_high(grasp, target, lift), quat),
                 (_lift(target, 0.06), quat), (target, quat), (_lift(target, RELEASE['retreat_rise']), quat)]
        try:
            failures, step, _ = hf.plan_segments(ctx, arm, joints, goals)
        except Exception as error:  # planning fallback: try the next height
            options.append(dict(lift=lift, error=repr(error)[:160]))
            continue
        options.append(dict(lift=lift, failures=failures, max_joint_step=step))
        if failures == 0 and step < REACH['max_joint_step']:
            return lift, options
    planned = [option for option in options if 'failures' in option]
    if not planned:
        return REACH['lifts'][0], options
    best = min(planned, key=lambda option: (option['failures'], option['max_joint_step']))
    return best['lift'], options


def high_place(px, sched, item, arm, grasp, target, quat, release=None):
    """hs.high_place (hammer) with an IK-reachable carry height."""
    name = item['label']
    T = CONFIG['timing']
    px.stage = 'toolbox_approach_' + name
    yield from px.move(arm, _lift(grasp, 0.085), quat, 1.0, T['approach'])
    yield from sched.lock.wait_turn(name, sched.counter)
    yield from px.move(arm, grasp, quat, 1.0, T['descend'])
    px.stage = 'toolbox_close_' + name
    yield from px.grip(arm, 0.0, duration=18)
    yield from px.hold(T['close_hold'])
    if release is not None:
        release.close(px._ctx, arm, item, grasp)
    lift, options = choose_lift(px, arm, grasp, target, quat)
    px._ctx.memory.setdefault('toolbox_tri80', {}).setdefault('carry_lift', {})[name] = dict(
        lift=lift, options=options)
    yield from px.move(arm, _lift(grasp, 0.06), quat, 0.0, T['lift1'])
    yield from px.move(arm, _lift(grasp, lift), quat, 0.0, T['lift2'])
    yield from sched.lock.acquire(arm, sched.counter)
    px.stage = 'toolbox_carry_' + name
    yield from px.move(arm, carry_high(grasp, target, lift), quat, 0.0, hs.carry_frames(grasp, target))
    if T['carry_settle']:
        yield from px.hold(T['carry_settle'])
    if release is not None:
        release.observe(px._ctx, item, arm)
    px.stage = 'toolbox_lower_' + name
    sched.lock.signal_next(name, sched.counter)
    yield from px.move(arm, _lift(target, 0.06), quat, 0.0, RELEASE['lower1'])
    if release is not None:
        release.observe(px._ctx, item, arm)
        target, record = release.target(target)
        px._ctx.memory['toolbox_tri80']['hammer_release_rgb'] = record
    yield from px.move(arm, target, quat, 0.0, RELEASE['lower2'])
    if RELEASE['settle']:
        yield from px.hold(RELEASE['settle'])
    px.stage = 'toolbox_release_' + name
    yield from px.grip(arm, 1.0, duration=RELEASE['open'])
    if RELEASE['open_hold']:
        yield from px.hold(RELEASE['open_hold'])
    yield from px.move(arm, _lift(target, RELEASE['retreat_rise']), quat, 1.0, RELEASE['retreat'])
    yield from px.home(arm, duration=T['home'])
    sched.lock.release(arm, sched.counter)


def tool_program(px, sched, item, arm, remeasure_first):
    ctx = px._ctx
    memory = ctx.memory.setdefault('toolbox_tri80', {})
    if remeasure_first:
        item, record = pf.remeasure(ctx, item)
        memory.setdefault('remeasure', []).append(record)
    name = item['label']
    if name == 'pliers':
        yield from dh.pliers_place(px, sched, item, arm)
        return
    grasp, target, quat = pf.pinch_frame(ctx, item, local_x(name), pf.GRASP_Z[name], 65.0)
    target = target + np.asarray(CONFIG['target_shift'].get(name, (0.0, 0.0, 0.0)), float)
    if name in CONFIG['high_lift']:
        target = target + np.array([0.0, 0.0, -RELEASE['target_drop']])
    memory.setdefault('frames', {})[name] = dict(grasp=grasp.tolist(),
        target=target.tolist(), quat=np.asarray(quat).tolist(), high_lift=CONFIG['high_lift'].get(name))
    if name in CONFIG['high_lift']:
        yield from high_place(px, sched, item, arm, grasp, target, quat)
    else:
        yield from hs.standard_place(px, sched, item, arm, grasp, target, quat)


def run(ctx):
    config = copy.deepcopy(CONFIG)
    yield from hf.run_with(ctx, tool_program, config)
