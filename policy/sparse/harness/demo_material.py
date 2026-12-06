"""Test-time demonstration material for the live demo study (one episode, nothing cached).

Run at the start of an episode with an environment that has pandas/pyarrow (the agent env does not):
  demo_material.py --task T --current-head IMG --out DIR [--detail 5] [--jobs 8]

Reads the official LeRobot demonstrations of the current task (selected by task name, as the protocol allows),
computes statistics over all of them from joints and gripper signals only (no video), picks detail demos by
first-frame similarity to the current head image (3 nearest + 2 from other layouts), and renders a table and two
contact sheets per detail demo. Everything is recomputed from the dataset on every call; the output folder belongs
to one episode. Writes material.json: the ordered text/image items for the study call.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

POLICY = Path(os.environ.get('SPARSE_POLICY') or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(POLICY / 'learning'))
import demos as D  # noqa: E402  (FK in sparse's convention, gripper events, phases, frame extraction)

ARMS = D.ARMS
N_DEMOS = 100
THUMB = (160, 120)
TILE = (320, 240)


def task_episodes(task):
    eps = pd.read_parquet(D.DATASET / 'meta/episodes/chunk-000/file-000.parquet', columns=D._EP_COLS)
    first, phrase = D.TASKS[task]
    sel = eps[(eps.episode_index >= first) & (eps.episode_index < first + N_DEMOS)]
    sel = sel[[phrase.lower() in list(t)[0].lower() for t in sel.tasks]].reset_index(drop=True)
    if sel.empty:
        raise RuntimeError(f'no official demonstrations found for {task}')
    return sel


def load_signals(sel):
    out = {}
    for (chunk, fidx), grp in sel.groupby(['data/chunk_index', 'data/file_index']):
        f = D.DATASET / 'data' / f'chunk-{int(chunk):03d}' / f'file-{int(fidx):03d}.parquet'
        ids = [int(x) for x in grp.episode_index]
        d = pd.read_parquet(f, filters=[('episode_index', 'in', ids)],
                            columns=['episode_index', 'frame_index', 'observation.state', 'action'])
        for ep, e in d.groupby('episode_index'):
            e = e.sort_values('frame_index')
            out[int(ep)] = (np.stack(e['observation.state'].values), np.stack(e['action'].values))
    return out


def pose_at(state, k, frame, base):
    P, R = D.fk_traj(state[frame:frame + 1, 7 * k:7 * k + 6], base)
    return P[0], R[0]


def analyse(state, action, B):
    """Events of both arms with the gripper pose where each event starts (aligned pose before the jaws move)."""
    n, events = len(state), []
    for k, a in enumerate(ARMS):
        for e in D.gripper_events(action[:, 7 * k + 6], state[:, 7 * k + 6]):
            p, R = pose_at(state, k, e['start_frame'], B[a])
            e = dict(e, arm=a, point=p, tool=R[:, 0], jaw=R[:, 1])
            # The recorded gripper state is the command (as in live observations), so a close cannot show what is
            # held; every close counts as a grasp.
            e['holding'] = e['kind'] == 'close'
            events.append(e)
    events.sort(key=lambda e: e['start_frame'])
    for i, e in enumerate(events):  # handover: a hold starts while the other arm holds; the other releases soon after
        if not e['holding']:
            continue
        other = [x for x in events[:i] if x['arm'] != e['arm']]
        if other and other[-1]['holding']:
            later = [x for x in events[i + 1:] if x['arm'] != e['arm']]
            e['handover'] = bool(later and later[0]['kind'] == 'open' and later[0]['start_frame'] - e['frame'] <= 75)
    return n, events


def _angle(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def hold_segments(P, Rm, f0, f1):
    """The parts of one hold in order. A step belongs to a turn (hand rotating at 1 deg/step or more), a move
    (1.5 mm/step or more without such rotation) or a still part; runs shorter than 3 steps join the part before
    them, and a move is cut where its vertical direction reverses by 8 mm or more."""
    n = f1 - f0
    if n < 3:
        return []
    rate = np.array([_angle(Rm[j], Rm[j + 1]) for j in range(f0, f1)])
    speed = np.linalg.norm(np.diff(P[f0:f1 + 1], axis=0), axis=1) * 1000
    lab = np.where(rate >= 1.0, 2, np.where(speed >= 1.5, 1, 0))
    runs = []
    for j, v in enumerate(lab):
        if runs and runs[-1][0] == v:
            runs[-1][2] = j + 1
        else:
            runs.append([int(v), j, j + 1])
    merged = []
    for r in runs:
        if merged and (r[2] - r[1] < 3 or merged[-1][0] == r[0]):
            merged[-1][2] = r[2]
        else:
            merged.append(r)
    cut = []
    for kind, a, b in merged:
        if kind != 1:
            cut.append((kind, a, b))
            continue
        z = P[f0 + a:f0 + b + 1, 2] * 1000
        start, ext, sign = 0, 0, 0
        for j in range(1, len(z)):
            d = z[j] - z[ext]
            if sign == 0:
                if abs(z[j] - z[0]) >= 8:
                    sign, ext = (1 if z[j] > z[0] else -1), j
            elif d * sign > 0:
                ext = j
            elif abs(d) >= 8:
                if ext - start >= 3:
                    cut.append((1, a + start, a + ext))
                    start = ext
                sign, ext = -sign, j
        cut.append((1, a + start, b))
    out = []
    for kind, a, b in cut:
        p0, p1 = P[f0 + a], P[f0 + b]
        out.append(dict(kind=('still', 'move', 'turn')[kind], start=int(a), steps=int(b - a),
                        rotation_deg=_angle(Rm[f0 + a], Rm[f0 + b]), up_mm=float((p1[2] - p0[2]) * 1000),
                        horizontal_mm=float(np.linalg.norm(p1[:2] - p0[:2]) * 1000),
                        peak_deg_step=float(rate[a:b].max()), peak_mm_step=float(speed[a:b].max()),
                        z_start=float(p0[2]), z_low=float(P[f0 + a:f0 + b + 1, 2].min())))
    return out


def segment_table(profiles_by_hold, limit=16):
    L = []
    for k, recs in enumerate(profiles_by_hold):
        recs = [r for r in recs if r.get('segments')]
        if not recs:
            continue
        seqs = Counter(tuple(x['kind'] for x in r['segments']) for r in recs)
        seq, cnt = seqs.most_common(1)[0]
        same = [r['segments'] for r in recs if tuple(x['kind'] for x in r['segments']) == seq]
        for i, kind in enumerate(seq[:limit]):
            m = lambda key, nd=0: rng([sg[i][key] for sg in same], nd)
            L.append(f"| {k + 1} | {i + 1} {kind} | {int(np.median([sg[i]['start'] for sg in same]))} | {m('steps')} | "
                     f"{m('rotation_deg')} | {m('up_mm')} | {m('horizontal_mm')} | {m('peak_deg_step', 1)} | "
                     f"{m('peak_mm_step', 1)} | {cnt} of {len(recs)} |")
        if len(seq) > limit:
            L.append(f"| {k + 1} | … {len(seq) - limit} more parts | | | | | | | | |")
    if not L:
        return []
    return ['', 'The parts of each hold in order (turn = the hand rotates, move = it travels without rotating, still = '
            'neither; a move is cut where its vertical direction reverses). A hold that is never released runs to the '
            'end of the demonstration. Median (range) over the demonstrations that share the most common order of parts; '
            'steps are demonstration steps, so "steps" and the peak rates say how fast each part is done.', '',
            '| hold # | part | starts at step after the close | steps | rotation deg | up mm | horizontal mm | '
            'peak deg/step | peak mm/step | demos with this order |', '|---|---|---|---|---|---|---|---|---|---|'] + L


def hold_profiles(state, events, B):
    """How the hand moves while it holds something: from the end of each close to the start of the same arm's
    next open. Heights are relative to the grasp height; rotation is the hand's rotation since the grasp."""
    out = []
    for k, a in enumerate(ARMS):
        es = [e for e in events if e['arm'] == a]
        P = Rm = None
        for i, e in enumerate(es):
            if e['kind'] != 'close':
                continue
            nxt = [x for x in es[i + 1:] if x['kind'] == 'open']
            to_end = not nxt and not [x for x in es[i + 1:] if x['kind'] == 'close']
            f0, f1 = e['frame'], (len(state) - 1 if to_end else nxt[0]['start_frame'] if nxt else -1)
            if f1 - f0 < 4:
                continue
            if P is None:
                P, Rm = D.fk_traj(state[:, 7 * k:7 * k + 6], B[a])
            p = P[f0:f1 + 1]
            rot = np.array([np.degrees(np.arccos(np.clip((np.trace(Rm[f0].T @ Rm[j]) - 1) / 2, -1, 1)))
                            for j in range(f0, f1 + 1)])
            z = (p[:, 2] - p[0, 2]) * 1000
            total = float(rot.max())
            rec = dict(arm=a, close_end=f0, steps=f1 - f0, rotation_deg=total, peak_up_mm=float(z.max()),
                       peak_step=int(z.argmax()), end_up_mm=float(z[-1]),
                       final_descent_mm=float(z.max() - z[-1]), final_descent_steps=int(f1 - f0 - z.argmax()),
                       travel_mm=float(np.linalg.norm(p[-1, :2] - p[0, :2]) * 1000), to_end=to_end,
                       segments=hold_segments(P, Rm, f0, f1))
            if total >= 15:
                j0, j1 = int(np.argmax(rot >= 0.1 * total)), int(np.argmax(rot >= 0.9 * total))
                rec.update(turn_start_step=j0, turn_end_step=j1, up_at_turn_start_mm=float(z[j0]),
                           up_at_turn_end_mm=float(z[j1]),
                           travel_at_turn_start_mm=float(np.linalg.norm(p[j0, :2] - p[0, :2]) * 1000))
            out.append(rec)
    out.sort(key=lambda r: r['close_end'])
    return out


def free_profiles(state, events, B):
    """The stretches in which a hand holds nothing (start to its first close, each open to its next close, last open
    to the end), each split into parts like a hold."""
    out, n = [], len(state)
    for k, a in enumerate(ARMS):
        es = sorted([e for e in events if e['arm'] == a], key=lambda e: e['start_frame'])
        spans, t, holding = [], 0, False
        for e in es:
            if e['kind'] == 'close' and not holding:
                spans.append((t, e['start_frame'])); holding = True
            elif e['kind'] == 'open':
                t, holding = e['frame'], False
        if not holding:
            spans.append((t, n - 1))
        P = Rm = None
        for i, (f0, f1) in enumerate(spans):
            if f1 - f0 < 8:
                continue
            if P is None:
                P, Rm = D.fk_traj(state[:, 7 * k:7 * k + 6], B[a])
            out.append(dict(arm=a, index=i, start=int(f0), steps=int(f1 - f0), segments=hold_segments(P, Rm, f0, f1)))
    return out


def free_table(free, stretches=4, limit=8):
    """free: {episode: [records of free_profiles]}."""
    L = []
    for a in ARMS:
        for i in range(stretches):
            recs = [r for rs in free.values() for r in rs if r['arm'] == a and r['index'] == i and r['segments']]
            if len(recs) < 3:
                continue
            seq, cnt = Counter(tuple(x['kind'] for x in r['segments']) for r in recs).most_common(1)[0]
            same = [r for r in recs if tuple(x['kind'] for x in r['segments']) == seq]
            for j, kind in enumerate(seq[:limit]):
                m = lambda key, nd=0: rng([r['segments'][j][key] for r in same], nd)
                L.append(f"| {a} | {i + 1} | {j + 1} {kind} | "
                         f"{int(np.median([r['start'] + r['segments'][j]['start'] for r in same]))} | {m('steps')} | "
                         f"{m('rotation_deg')} | {m('up_mm')} | {m('horizontal_mm')} | {m('z_low', 3)} | "
                         f"{m('peak_mm_step', 1)} | {cnt} of {len(recs)} |")
            if len(seq) > limit:
                L.append(f"| {a} | {i + 1} | … {len(seq) - limit} more parts | | | | | | | | |")
    if not L:
        return []
    return ['', 'The parts of each stretch in which a hand holds nothing (from the start to its first close, from each '
            'open to its next close, from its last open to the end), split like a hold: turn / move / still. A motion '
            'that works without a gripper event (pushing, sweeping, pressing, waiting) shows here: a long still part '
            'is a wait, a move with the hand low and a long horizontal travel is a push. Median (range) over the '
            'demonstrations that share the most common order of parts.', '',
            '| arm | stretch # | part | starts at demo step | steps | rotation deg | up mm | horizontal mm | '
            'lowest hand height z m | peak mm/step | demos with this order |', '|---|---|---|---|---|---|---|---|---|---|---|'] + L


def pooled_table(profs):
    """All holds of all demonstrations together, whatever their order."""
    pct = lambda v, nd=0: f'{np.median(v):.{nd}f} ({np.percentile(v, 10):.{nd}f}–{np.percentile(v, 90):.{nd}f})'
    L = []
    for a in ARMS:
        recs = [r for p in profs.values() for r in p if r['arm'] == a]
        if len(recs) < 5:
            continue
        g = lambda key: [r[key] for r in recs]
        L.append(f"| {a} | {len(recs)} | {pct(g('steps'))} | {pct(g('peak_up_mm'))} | {pct(g('final_descent_mm'))} | "
                 f"{pct(g('travel_mm'))} | {pct(g('rotation_deg'))} |")
    if not L:
        return []
    return ['', 'All holds of all demonstrations pooled, whatever their order (use this when the demonstrations handle '
            'the objects in different orders, so that hold # k is not the same object everywhere). Median (10th–90th '
            'percentile).', '',
            '| arm | holds | steps | highest point above the grasp mm | final descent before release mm | '
            'horizontal travel mm | hand rotation deg |', '|---|---|---|---|---|---|---|'] + L


def profile_table(profiles_by_hold):
    """profiles_by_hold: list (hold number) of lists of profile records."""
    L = ['| hold # | steps | hand rotation deg | straight up before the turn starts mm | turn runs from step … to step … '
         '(counted from the end of the close) | up when the turn ends mm | highest point mm (at step) | final descent '
         'before release mm (steps) | horizontal travel mm |', '|---|---|---|---|---|---|---|---|---|']
    for k, recs in enumerate(profiles_by_hold):
        if not recs:
            continue
        m = lambda key, nd=0: rng([r[key] for r in recs if key in r], nd) if any(key in r for r in recs) else '—'
        turned = [r for r in recs if 'turn_start_step' in r]
        L.append(f"| {k + 1} | {m('steps')} | {m('rotation_deg')} | "
                 + (f"{m('up_at_turn_start_mm')} | {int(np.median([r['turn_start_step'] for r in turned]))} to "
                    f"{int(np.median([r['turn_end_step'] for r in turned]))} | {m('up_at_turn_end_mm')}"
                    if len(turned) * 2 >= len(recs) else 'no large turn | — | —')
                 + f" | {m('peak_up_mm')} ({int(np.median([r['peak_step'] for r in recs]))}) | "
                   f"{m('final_descent_mm')} ({int(np.median([r['final_descent_steps'] for r in recs]))}) | {m('travel_mm')} |")
    return L


def event_profiles(state, events, B, win=10):
    """How the hand moves just before, during and just after each gripper event (grasp point, world frame)."""
    n = len(state)
    out, cache = [], {}
    for e in events:
        a = e['arm']
        if a not in cache:
            k = ARMS.index(a)
            cache[a] = D.fk_traj(state[:, 7 * k:7 * k + 6], B[a])
        P, Rm = cache[a]
        s, f = e['start_frame'], e['frame']
        tool = Rm[s][:, 0]

        def seg(i, j):
            i, j = max(0, i), min(n - 1, j)
            d = (P[j] - P[i]) * 1000
            rot = float(np.degrees(np.arccos(np.clip((np.trace(Rm[i].T @ Rm[j]) - 1) / 2, -1, 1))))
            return dict(up=float(d[2]), horiz=float(np.linalg.norm(d[:2])), along_tool=float(d @ tool), rot=rot)
        # how far the hand keeps going in its first direction after the event before it turns or changes direction
        straight, j0 = 0.0, None
        for j in range(f + 1, min(n, f + 40)):
            d = P[j] - P[f]
            L = float(np.linalg.norm(d))
            if L < 0.004:
                continue
            if j0 is None:
                j0 = d / L
            ang = float(np.degrees(np.arccos(np.clip((np.trace(Rm[f].T @ Rm[j]) - 1) / 2, -1, 1))))
            if float(d @ j0) / L < 0.94 or ang > 8:
                break
            straight = L * 1000
        still = max([j for j in range(s, max(s - 30, 0), -1) if np.linalg.norm(P[s] - P[j]) < 0.0015] or [s])
        out.append(dict(arm=a, kind=e['kind'], frame=f, start=s, z=float(P[s][2]), before=seg(s - win, s),
                        during=seg(s, f), after=seg(f, f + win), straight_after_mm=straight,
                        straight_dir_up=float(j0[2]) if j0 is not None else 0.0,
                        straight_dir_tool=float(j0 @ tool) if j0 is not None else 0.0,
                        wait_before_steps=s - min(still, s), steps=f - s))
    return out


def event_profile_table(groups, win=10):
    """groups: list of (label, [profile records])."""
    L = [f'| event | n | hand height z m | last {win} steps before: up / sideways / along the tool axis mm | hand moves '
         f'while the jaws move mm | first {win} steps after: up / sideways / along the tool axis mm (rotation deg) | '
         'keeps its first direction after the event for mm (that direction: share upward, share along the tool axis) |',
         '|---|---|---|---|---|---|---|']
    md = lambda v: float(np.median(v))
    for label, recs in groups:
        if not recs:
            continue
        b = lambda w, key: md([r[w][key] for r in recs])
        L.append(f"| {label} | {len(recs)} | {rng([r['z'] for r in recs], 3)} | "
                 f"{b('before', 'up'):+.0f} / {b('before', 'horiz'):.0f} / {b('before', 'along_tool'):+.0f} | "
                 f"{md([np.hypot(r['during']['up'], r['during']['horiz']) for r in recs]):.0f} | "
                 f"{b('after', 'up'):+.0f} / {b('after', 'horiz'):.0f} / {b('after', 'along_tool'):+.0f} "
                 f"({b('after', 'rot'):.0f}) | {rng([r['straight_after_mm'] for r in recs], 0)} "
                 f"({md([r['straight_dir_up'] for r in recs]):+.2f}, {md([r['straight_dir_tool'] for r in recs]):+.2f}) |")
    return L


def fmt_v(v, nd=3):
    return '[' + ', '.join(f'{x:.{nd}f}' for x in v) + ']'


def rng(vals, nd=3, unit=''):
    v = np.asarray(vals, float)
    return f'{np.median(v):.{nd}f}{unit} ({v.min():.{nd}f}–{v.max():.{nd}f})'


def statistics(task, signals, B):
    per = {ep: analyse(st, ac, B) for ep, (st, ac) in signals.items()}
    lengths = [n for n, _ in per.values()]
    L = [f'## Statistics over all {len(per)} official demonstrations of this task', '',
         'Computed from recorded joints and gripper commands (no images). One demo frame = one control step (25 Hz). '
         'Positions are grasp points in the world frame of your observations (metres), taken where each gripper '
         'event starts (the aligned pose just before the jaws move); tool = approach axis, jaw = opening axis. '
         'Recorded gripper values are commands, so they do not show whether or how wide something was held. '
         'A per-demo table of every grasp and release is in /work/demo_study/all_demos.csv. The hand path of every '
         'demonstration at every step is in /work/demo_study/trajectories.npz (numpy: episode, step, and for left_ / '
         'right_: xyz in metres, tool axis, jaw axis, gripper command), for any amount the tables do not give.', '',
         f'- Length: median {int(np.median(lengths))} steps, range {min(lengths)}–{max(lengths)}.']
    seqs = Counter(' → '.join(f"{e['arm'][0].upper()} {e['kind']}" for e in ev) for _, ev in per.values())
    L.append(f'- Gripper event sequences (most common of {len(seqs)} distinct):')
    for s, c in seqs.most_common(3):
        L.append(f'  - {c}× {s}')
    holds = {ep: [e for e in ev if e['holding']] for ep, (_, ev) in per.items()}
    nh = Counter(len(h) for h in holds.values())
    L.append('- Grasps per demo: ' + ', '.join(f'{k}: {v}×' for k, v in sorted(nh.items())))
    ho = sum(any(e.get('handover') for e in h) for h in holds.values())
    L.append(f'- Demos with a handover between arms: {ho} of {len(per)}.')
    side = Counter((('x<0' if e['point'][0] < 0 else 'x≥0'), e['arm']) for h in holds.values() for e in h)
    L.append('- Arm used for a grasp vs where the grasp point is: ' + '; '.join(
        f'{s}: ' + ', '.join(f'{a} {side[(s, a)]}' for a in ARMS) for s in ('x<0', 'x≥0')))
    L += ['', '| grasp # | demos | arm (count) | grasp point median (range per axis) | tool axis median | jaw axis median '
          '| commanded gap mm | starts at step | release point median | steps grasp→release |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for k in range(max(nh) if nh else 0):
        hk = [(ep, h[k]) for ep, h in holds.items() if len(h) > k]
        if not hk:
            continue
        pts = np.array([e['point'] for _, e in hk])
        rel, dur = [], []
        for ep, e in hk:
            nxt = [x for x in per[ep][1] if x['arm'] == e['arm'] and x['kind'] == 'open' and x['start_frame'] > e['frame']]
            if nxt:
                rel.append(nxt[0]['point'])
                dur.append(nxt[0]['start_frame'] - e['frame'])
        arms = Counter(e['arm'] for _, e in hk)
        span = ', '.join(f'{lo:.3f}–{hi:.3f}' for lo, hi in zip(pts.min(0), pts.max(0)))
        L.append(f"| {k + 1} | {len(hk)} | {', '.join(f'{a} {c}' for a, c in arms.items())} | "
                 f"{fmt_v(np.median(pts, 0))} ({span}) | {fmt_v(np.median([e['tool'] for _, e in hk], 0), 2)} | "
                 f"{fmt_v(np.median([e['jaw'] for _, e in hk], 0), 2)} | "
                 f"{rng([e['commanded_gap_mm'] for _, e in hk], 1)} | {int(np.median([e['frame'] for _, e in hk]))} | "
                 f"{fmt_v(np.median(rel, 0)) if rel else '—'} | {int(np.median(dur)) if dur else '—'} |")
    profs = {ep: hold_profiles(signals[ep][0], ev, B) for ep, (_, ev) in per.items()}
    nmax = max((len(p) for p in profs.values()), default=0)
    if nmax:
        L += ['', 'How the hand moves while it holds something (from the end of each close to the start of that '
              "arm's next open, or to the end of the demonstration when it does not open again), median (range) over all demonstrations. Heights are relative to the height of the "
              'grasp; a held part needs this much room below it before it is turned.', '']
        L += profile_table([[p[k] for p in profs.values() if len(p) > k] for k in range(nmax)])
        L += segment_table([[p[k] for p in profs.values() if len(p) > k] for k in range(nmax)])
    L += pooled_table(profs)
    L += free_table({ep: free_profiles(signals[ep][0], ev, B) for ep, (_, ev) in per.items()})
    eprof = {ep: event_profiles(signals[ep][0], ev, B) for ep, (_, ev) in per.items()}
    keys = Counter((i, r['arm'], r['kind']) for p in eprof.values() for i, r in enumerate(p))
    if keys:
        L += ['', 'How the hand moves around each gripper event, median over the demonstrations that have this event '
              '(grasp point in the world frame; "along the tool axis" is positive in the approach direction, so a '
              'negative value after a close means the hand backs out the way it came). The last column says how the '
              'part is taken out of, or left in, its support: straight up, along the tool, or sideways, and how far '
              'before anything else happens.', '']
        groups = [(f"#{i + 1} {a} {kind}", [p[i] for p in eprof.values()
                                             if len(p) > i and p[i]['arm'] == a and p[i]['kind'] == kind])
                  for (i, a, kind), c in sorted(keys.items()) if c >= 3]
        L += event_profile_table(groups[:16])
        if len(groups) > 16:
            L.append(f'(first 16 of {len(groups)} event kinds shown; the later ones are in the per-demo tables)')
    last_open = [max([e['frame'] for e in ev if e['kind'] == 'open'] or [0]) for _, ev in per.values()]
    L.append('')
    L.append(f'- Steps after the last release until the demo ends (return to home): median '
             f'{int(np.median([n - f for (n, _), f in zip(per.values(), last_open)]))}.')
    return '\n'.join(L) + '\n', per


def first_frame(row, size=THUMB):
    key = D.CAMS['cam_head']
    chunk, fidx = int(row[f'videos/{key}/chunk_index']), int(row[f'videos/{key}/file_index'])
    t0 = float(row[f'videos/{key}/from_timestamp'])
    src = D.DATASET / 'videos' / key / f'chunk-{chunk:03d}' / f'file-{fidx:03d}.mp4'
    cmd = [D.FFMPEG, '-hide_banner', '-loglevel', 'fatal', '-ss', f'{t0:.3f}', '-i', str(src), '-frames:v', '1',
           '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{size[0]}x{size[1]}', '-']
    buf = subprocess.run(cmd, capture_output=True, check=True, timeout=60).stdout
    return np.frombuffer(buf[:size[0] * size[1] * 3], np.uint8).reshape(size[1], size[0], 3)


def _norm(img):
    """Blurred table region with each colour channel's mean removed (demo video and live JPEG differ in brightness)."""
    h, w = img.shape[:2]
    crop = cv2.GaussianBlur(img, (5, 5), 0)[int(0.15 * h):int(0.65 * h), int(0.10 * w):int(0.90 * w)].astype(np.float32)
    return crop - crop.reshape(-1, 3).mean(0)


def select(sel, current_head, detail, jobs):
    """Demo and live head cameras share one view (table-plane homography checked offline: identity within 1 px)."""
    cur = _norm(cv2.resize(cv2.imread(str(current_head)), THUMB, interpolation=cv2.INTER_AREA))
    rows = [r for _, r in sel.iterrows()]
    with ThreadPoolExecutor(jobs) as ex:
        thumbs = list(ex.map(first_frame, rows))
    dist = [float(np.abs(_norm(t) - cur).mean()) for t in thumbs]
    order = list(np.argsort(dist))
    near = order[:min(detail, max(3, round(detail * 0.6)))]
    rest = order[len(near):]
    far = [rest[int(q * (len(rest) - 1))] for q in np.linspace(0.7, 0.9, max(0, detail - len(near)))] if rest else []
    picks = [(int(rows[i].episode_index), 'similar layout', dist[i]) for i in near] + \
            [(int(rows[i].episode_index), 'different layout', dist[i]) for i in far]
    return picks, {int(rows[i].episode_index): dist[i] for i in range(len(rows))}


def label(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(img, text, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def sheet(tiles, cols, path):
    rows = (len(tiles) + cols - 1) // cols
    canvas = np.zeros((rows * TILE[1], cols * TILE[0], 3), np.uint8)
    for i, (img, text) in enumerate(tiles):
        r, c = divmod(i, cols)
        canvas[r * TILE[1]:(r + 1) * TILE[1], c * TILE[0]:(c + 1) * TILE[0]] = label(
            cv2.resize(img, TILE, interpolation=cv2.INTER_AREA), text)
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])


def evenly(items, k):
    if len(items) <= k:
        return items
    idx = np.linspace(0, len(items) - 1, k).round().astype(int)
    return [items[i] for i in idx]


def detail_demo(row, state, action, B, why, d, out):
    ep = int(row.episode_index)
    n = len(state)
    P, Rs, ev = {}, {}, {}
    for k, a in enumerate(ARMS):
        P[a], Rs[a] = D.fk_traj(state[:, 7 * k:7 * k + 6], B[a])
        ev[a] = D.gripper_events(action[:, 7 * k + 6], state[:, 7 * k + 6])
    ph = D.phases(n, P, Rs, ev)
    _, events = analyse(state, action, B)
    tmp = out / f'frames_{ep}'
    tmp.mkdir(parents=True, exist_ok=True)
    mid = {}  # views in the middle of a hold: where the turn starts (or half way) and the highest point
    for r in evenly(hold_profiles(state, events, B), 3):
        a_ = r['close_end'] + r.get('turn_start_step', r['steps'] // 2)
        b_ = r['close_end'] + r['peak_step']
        mid.setdefault(a_, f"{r['arm']} holding, " + ('turn starts' if 'turn_start_step' in r else 'half way'))
        mid.setdefault(b_, f"{r['arm']} holding, highest point")
    head_frames = sorted({0, n - 1} | {e['start_frame'] for e in evenly(events, 6)} | {f for f in mid if 0 < f < n - 1})
    wrist = [(f"cam_{e['arm']}_wrist", e['start_frame'], e) for e in evenly(events, 6)]
    after = {}  # the same wrist just after a close has finished and once the hand has started to move away
    for e in evenly([x for x in events if x['kind'] == 'close'], 3):
        for off, txt in ((2, 'just after close'), (9, 'moving off after close')):
            if e['frame'] + off < n - 1:
                after[(f"cam_{e['arm']}_wrist", e['frame'] + off)] = (e, txt)
    files = {}
    for cam in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
        frames = head_frames if cam == 'cam_head' else sorted({f for c, f, _ in wrist if c == cam}
                                                              | {f for (c, f) in after if c == cam})
        if frames:
            for f, nm in D.extract(row, cam, frames, tmp).items():
                files[(cam, f)] = tmp / nm
    def what(f):
        es = [e for e in events if e['start_frame'] == f]
        return ', '.join(f"{e['arm'][0].upper()} {e['kind']}" for e in es)
    head_tiles = [(cv2.imread(str(files[('cam_head', f)])), f"step {f}" + (f" before {what(f)}" if what(f) else
                   (' start' if f == 0 else ' end' if f == n - 1 else ' ' + mid.get(f, '')))) for f in head_frames]
    wrist_tiles = [(f, cv2.imread(str(files[(c, f)])), f"step {f} {e['arm']} wrist before {e['kind']}")
                   for c, f, e in wrist]
    wrist_tiles += [(f, cv2.imread(str(files[(c, f)])), f"step {f} {e['arm']} wrist {txt}")
                    for (c, f), (e, txt) in after.items()]
    wrist_tiles = [(im, tx) for _, im, tx in sorted(wrist_tiles, key=lambda x: x[0])]
    hs, ws = out / f'demo_{ep}_head.jpg', out / f'demo_{ep}_wrist.jpg'
    sheet(head_tiles, 4, hs)
    sheet(wrist_tiles, 3, ws)
    T = [f'### Demo {ep} ({why}; first-frame difference {d:.1f})', '', f'Length {n} steps.', '',
         '| step | arm | event | commanded gap mm | grasp point | tool axis | jaw axis |', '|---|---|---|---|---|---|---|']
    for e in events:
        T.append(f"| {e['start_frame']}–{e['frame']} | {e['arm']} | {e['kind']}"
                 f"{' (handover)' if e.get('handover') else ''} | {e['commanded_gap_mm']} | "
                 f"{fmt_v(e['point'])} | {fmt_v(e['tool'], 2)} | {fmt_v(e['jaw'], 2)} |")
    T += ['', '| phase | steps | active | moved mm | rotation deg | peak m/s | ends with |', '|---|---|---|---|---|---|---|']
    for p in ph:
        act = p['active_arms']
        T.append(f"| {p['start_frame']}–{p['end_frame']} | {p['steps']} | {','.join(act)} | "
                 + '; '.join(f"{a[0]} {p['arms'][a]['displacement_mm']:.0f}" for a in act) + ' | '
                 + '; '.join(f"{a[0]} {p['arms'][a]['rotation_deg']:.0f}" for a in act) + ' | '
                 + '; '.join(f"{a[0]} {p['arms'][a]['peak_speed_mps']:.2f}" for a in act) + ' | '
                 + ', '.join(f"{x['arm'][0]} {x['kind']}" for x in p['events_at_end']) + ' |')
    ep_ = event_profiles(state, events, B)
    if ep_:
        T += ['', 'Around each gripper event:', '']
        T += event_profile_table([(f"#{i + 1} {r['arm']} {r['kind']}", [r]) for i, r in enumerate(ep_[:12])])
        if len(ep_) > 12:
            T.append(f'(first 12 of {len(ep_)} events)')
    hp = hold_profiles(state, events, B)
    if hp:
        T += ['', 'While holding (heights relative to the grasp height):', '']
        T += profile_table([[r] for r in hp])
        T += segment_table([[r] for r in hp])
    text = '\n'.join(T) + '\n'
    (out / f'demo_{ep}.md').write_text(text)
    return text, hs, ws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True)
    ap.add_argument('--current-head', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--detail', type=int, default=5)
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sel = task_episodes(a.task)
    signals = load_signals(sel)
    B = D.bases()
    stats, per = statistics(a.task, signals, B)
    (out / 'stats.md').write_text(stats)
    lines = ['episode,length,event,step_start,step,arm,kind,x,y,z,tool_x,tool_y,tool_z,jaw_x,jaw_y,jaw_z']
    for ep, (n, ev) in sorted(per.items()):
        for i, e in enumerate(ev):
            lines.append(','.join(map(str, [ep, n, i, e['start_frame'], e['frame'], e['arm'], e['kind'],
                                            *[round(float(x), 4) for x in (*e['point'], *e['tool'], *e['jaw'])]])))
    (out / 'all_demos.csv').write_text('\n'.join(lines) + '\n')
    tj = {k: [] for k in ('episode', 'step', 'left_xyz', 'left_tool', 'left_jaw', 'left_gripper', 'right_xyz',
                          'right_tool', 'right_jaw', 'right_gripper')}
    for ep, (state, action) in sorted(signals.items()):
        n = len(state)
        tj['episode'].append(np.full(n, ep, np.int32)); tj['step'].append(np.arange(n, dtype=np.int32))
        for k, arm in enumerate(ARMS):
            P, Rm = D.fk_traj(state[:, 7 * k:7 * k + 6], B[arm])
            tj[arm + '_xyz'].append(np.asarray(P, np.float32)); tj[arm + '_tool'].append(np.asarray(Rm[:, :, 0], np.float32))
            tj[arm + '_jaw'].append(np.asarray(Rm[:, :, 1], np.float32))
            tj[arm + '_gripper'].append(np.asarray(action[:, 7 * k + 6], np.float32))
    np.savez_compressed(out / 'trajectories.npz', **{k: np.concatenate(v) for k, v in tj.items()})
    picks, dists = select(sel, a.current_head, a.detail, a.jobs)
    items = [{'type': 'text', 'text': stats},
             {'type': 'text', 'text': 'CURRENT head camera of this episode (for comparing layouts):'},
             {'type': 'image', 'path': str(Path(a.current_head).resolve())},
             {'type': 'text', 'text': f'## {len(picks)} demonstrations in detail\n\nThe first {sum(w == "similar layout" for _, w, _ in picks)} '
                                     'have the head-camera first frame most similar to the current one; the others come from '
                                     'different layouts. Each has an event table, a phase table, a head-camera sheet (start, the '
                                     'step before each gripper event, views during a hold where the turn starts and at '
                                     'the highest point, end) and a wrist-camera sheet (the moving arm\'s wrist view '
                                     'just before its gripper events, and for closes also just after the jaws have closed and '
                                     'once the hand has started to move away).'}]
    for ep, why, d in picks:
        row = sel[sel.episode_index == ep].iloc[0]
        text, hs, ws = detail_demo(row, *signals[ep], B, why, d, out)
        items += [{'type': 'text', 'text': text}, {'type': 'image', 'path': str(hs.resolve())},
                  {'type': 'image', 'path': str(ws.resolve())}]
    meta = {'task': a.task, 'n_demos': len(signals), 'picks': picks, 'first_frame_difference': dists,
            'seconds': round(time.time() - t0, 1), 'dataset': str(D.DATASET)}
    (out / 'selection.json').write_text(json.dumps(meta, indent=1))
    (out / 'material.json').write_text(json.dumps({'items': items, 'meta': meta}, indent=1, ensure_ascii=False))
    print(json.dumps({'ok': True, 'seconds': meta['seconds'], 'picks': picks}))


if __name__ == '__main__':
    main()
