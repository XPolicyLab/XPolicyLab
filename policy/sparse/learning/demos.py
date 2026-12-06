"""Demo preprocessing: LeRobot v3.0 demos -> per-episode material for the demo study. No API calls.

For each selected demo: end-effector trajectory in sparse's convention (grasp_point / tool_axis / jaw_axis, from the
recorded joints through sparse's URDF kinematics, arm bases fitted at the home pose and checked against recorded poses:
0.00 mm median error), gripper events (with the settled jaw gap after each close), phases (cut at gripper events
and end-effector speed minima, with steps / displacement / rotation / peak speed), and key frames from the three
cameras (phase boundaries, two per phase interior, one head frame every 25 frames).

Usage: demos.py --tasks <task>,... [--picks 0,19,39,59,79,99] [--out DIR] [--jobs 8]
"""
import argparse
import json
import math
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import os
import numpy as np
import pandas as pd

POLICY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(POLICY / 'controller'))
from collision import RobotGeometry  # noqa: E402  (pure numpy URDF kinematics)
from robot_geometry import GRASP_POINT_OFFSET_M, jaw_gap_mm  # noqa: E402

# Official demonstrations (LeRobot v3.0 video export of RoboDojo-Benchmark/RoboDojo); see README, Model Assets.
DATASET = Path(os.environ.get('SPARSE_DEMO_DATASET') or POLICY / 'datasets/RoboDojo_lerobot_v30_video')
FFMPEG = os.environ.get('SPARSE_FFMPEG') or 'ffmpeg'       # needs an AV1 decoder (libdav1d)
OUT = Path(os.environ.get('SPARSE_DEMO_OUT') or 'demo_out')
FPS = 25
CAMS = {'cam_head': 'observation.images.cam_high', 'cam_left_wrist': 'observation.images.cam_left_wrist',
        'cam_right_wrist': 'observation.images.cam_right_wrist'}
# First train episode of each task, and a phrase of its instruction (checked against the dataset).
TASKS = {'build_tower': (100, 'Build a tower'), 'deposit_coin': (400, 'insert it precisely into the coin bank'),
         'fasten_screws': (600, 'tighten each screw'), 'insert_key': (1200, 'Pick up the key'),
         'insert_tubes': (1300, 'Insert the three tubes'), 'play_Xylophone': (1900, 'strike all xylophone'),
         'plug_in_charger': (2200, 'Plug the charger'), 'pour_balls_into_vase': (2300, 'Pour all the balls'),
         # generalization
         'stack_bowls': (3000, 'Stack the three bowls'), 'push_T': (2600, 'Push the T-shaped block'),
         'pack_objects_into_box': (1800, 'Place all the objects into the box'), 'fold_clothes': (900, 'Fold the clothes'),
         'hang_mugs': (1000, 'Hang all the mugs'), 'sweep_blocks': (3400, 'Pick up the broom'),
         'pour_liquid_into_cup': (2400, 'Pour the liquid'), 'make_toast': (1500, 'two slices of bread'),
         'arrange_largest_number': (0, 'largest possible number'), 'sort_nesting_dolls_by_size': (2800, 'nesting dolls'),
         'store_laptop_and_headphones': (3100, 'Hang the headphones'), 'stack_blocks': (2900, 'Stack the three blocks'),
         # memory
         'cover_blocks': (300, 'Cover the blocks'), 'match_and_pick_from_conveyor': (1600, 'first object on the conveyor'),
         'swap_blocks': (3300, 'Swap the two blocks'), 'swap_T': (3200, 'two T-shaped blocks'),
         'press_by_number': (2500, 'Press the two red buttons'), 'imitate_sorting_sequence': (1100, 'object placement order'),
         # long-horizon
         'fill_pen_holder': (800, 'Hold the pen holder'), 'classify_objects': (200, 'Sort the objects by category'),
         'put_bottles_into_dustbin': (2700, 'throw them into the dustbin'), 'play_tic_tac_toe': (2100, 'Play tic-tac-toe'),
         'fill_egg_holder': (700, 'four eggs'), 'organize_table': (1700, 'Place the alarm clock'),
         'make_kong': (1400, 'declare a kong'), 'play_stacking_toy': (2000, 'Place all stacking toy pieces')}
# the randomized configurations of the generalization tasks use the base task's demonstrations
TASKS.update({t + '_random': TASKS[t] for t in ['stack_bowls', 'push_T', 'pack_objects_into_box', 'fold_clothes', 'hang_mugs', 'sweep_blocks', 'pour_liquid_into_cup', 'make_toast', 'arrange_largest_number', 'sort_nesting_dolls_by_size', 'store_laptop_and_headphones', 'stack_blocks']})
DEFAULT_PICKS = [math.floor(i * 99 / 5) for i in range(6)]       # 0, 19, 39, 59, 79, 99
# Home pose from a sparse observation (all joints 0): grasp point and frame columns [tool, jaw].
HOME = {'left': ([-0.29957286915003756, -0.20729987567387193, 0.9215000306075757],
                 [-0.0003020243274411971, 0.9999999543906514, 2.364039793648053e-08],
                 [-0.9999999543906409, -0.00030202432743786645, -1.46063929199677e-07]),
        'right': ([0.30042715469182035, -0.20729987567387193, 0.9215000306075757],
                  [-0.0003020243274411971, 0.9999999543906514, 2.364039793648053e-08],
                  [-0.9999999543906409, -0.00030202432743786645, -1.46063929199677e-07])}
ARMS = ('left', 'right')
GEO = RobotGeometry()


def _frame(tool, jaw):
    x, y = np.asarray(tool, float), np.asarray(jaw, float)
    return np.stack([x, y, np.cross(x, y)], 1)


def bases():
    out = {}
    for a in ARMS:
        g, tool, jaw = HOME[a]
        R = _frame(tool, jaw)
        T = GEO.frames(np.zeros(6))['link6']
        base_r = R @ T[:3, :3].T
        out[a] = ((np.asarray(g) - GRASP_POINT_OFFSET_M * R[:, 0]) - base_r @ T[:3, 3], base_r)
    return out


def fk_traj(q, base):
    """q: (T, 6) joints -> grasp points (T,3) and rotations (T,3,3) in sparse's convention."""
    P, Rs = [], []
    for row in q:
        T = GEO.frames(row)['link6']
        R = base[1] @ T[:3, :3]
        P.append(base[0] + base[1] @ T[:3, 3] + GRASP_POINT_OFFSET_M * R[:, 0])
        Rs.append(R)
    return np.asarray(P), np.asarray(Rs)


def rot_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def smooth(x, k=5):
    if len(x) < k:
        return x
    pad = np.pad(x, (k // 2, k - 1 - k // 2), mode='edge')
    return np.convolve(pad, np.ones(k) / k, mode='valid')


def gripper_events(cmd, state, min_change=0.15):
    """Close/open events from the commanded gripper (0 closed .. 1 open). Commands ramp and wide parts (a cup)
    stop around 0.56, so an event is a change of > min_change between two settled levels (|step| < 0.005 for
    >= 4 frames), not a fixed threshold. frame = when the new level is reached; settled gap from the measured value."""
    n = len(cmd)
    still = np.r_[True, np.abs(np.diff(cmd)) < 0.005]
    runs, t = [], 0
    while t < n:  # settled runs
        if still[t]:
            s = t
            while t < n and still[t]:
                t += 1
            if t - s >= 4 or s == 0 or t == n:
                runs.append((s, t - 1, float(np.median(cmd[s:t]))))
        else:
            t += 1
    ev = []
    for (s0, e0, lv0), (s1, e1, lv1) in zip(runs, runs[1:]):
        if abs(lv1 - lv0) <= min_change:
            continue
        e = {'frame': int(s1), 'start_frame': int(e0), 'kind': 'close' if lv1 < lv0 else 'open',
             'command_level': round(lv1, 2), 'commanded_gap_mm': round(jaw_gap_mm(lv1), 1)}
        if lv1 < lv0:
            w = state[min(n - 1, s1 + 3):min(n, s1 + 14)]
            if len(w):
                e['settled_gap_mm'] = round(jaw_gap_mm(float(np.median(w))), 1)
        ev.append(e)
    # merge a level change split into two plateaus in the same direction within 10 frames
    out = []
    for e in ev:
        if out and out[-1]['kind'] == e['kind'] and e['start_frame'] - out[-1]['frame'] <= 10:
            out[-1] = dict(e, start_frame=out[-1]['start_frame'])
        else:
            out.append(e)
    return out


def phases(n, P, Rs, events):
    speed = np.zeros(n)
    for a in ARMS:
        v = np.r_[0.0, np.linalg.norm(np.diff(P[a], axis=0), axis=1) * FPS]
        speed = np.maximum(speed, smooth(v))
    cuts = {0, n - 1} | {e['frame'] for a in ARMS for e in events[a]}
    low = speed < 0.01
    t = 0
    while t < n:  # middle of each pause of >= 4 frames
        if low[t]:
            s = t
            while t < n and low[t]:
                t += 1
            if t - s >= 4:
                cuts.add((s + t - 1) // 2)
        t += 1
    keep = []
    for c in sorted(cuts):  # merge cuts closer than 12 frames (events win over pauses)
        is_event = any(c == e['frame'] for a in ARMS for e in events[a])
        if keep and c - keep[-1][0] < 12 and c != n - 1:
            if is_event and not keep[-1][1]:
                keep[-1] = (c, True)
            continue
        keep.append((c, is_event))
    cuts = [c for c, _ in keep]
    if cuts[-1] != n - 1:
        cuts.append(n - 1)
    out = []
    for i in range(len(cuts) - 1):
        s, e = cuts[i], cuts[i + 1]
        arms = {}
        for a in ARMS:
            seg = P[a][s:e + 1]
            path = float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum()) if len(seg) > 1 else 0.0
            arms[a] = {'displacement_mm': round(float(np.linalg.norm(seg[-1] - seg[0])) * 1000, 1),
                       'path_mm': round(path * 1000, 1), 'rotation_deg': round(rot_deg(Rs[a][s], Rs[a][e]), 1),
                       'peak_speed_mps': round(float(np.max(np.linalg.norm(np.diff(seg, axis=0), axis=1)) * FPS) if len(seg) > 1 else 0.0, 3),
                       'start': [round(x, 4) for x in P[a][s]], 'end': [round(x, 4) for x in P[a][e]]}
        active = [a for a in ARMS if arms[a]['path_mm'] > 10] or [max(ARMS, key=lambda a: arms[a]['path_mm'])]
        evs = [dict(e2, arm=a) for a in ARMS for e2 in events[a] if s < e2['frame'] <= e]
        out.append({'index': i, 'start_frame': s, 'end_frame': e, 'steps': e - s, 'active_arms': active,
                    'arms': arms, 'events_at_end': evs})
    return out


def key_frames(n, ph):
    want = {}  # frame -> set(cams) and reasons
    def add(f, cams, why):
        f = int(min(max(f, 0), n - 1))
        d = want.setdefault(f, {'cams': set(), 'why': set()})
        d['cams'] |= set(cams)
        d['why'].add(why)
    # long demos have 15-50 phases: full views only where a phase is long enough
    long_demo = len(ph) > 10
    for p in ph:
        wrist = [f'cam_{a}_wrist' for a in p['active_arms']]
        short = long_demo and p['steps'] < 20
        add(p['start_frame'], ['cam_head'] + ([] if short else wrist if long_demo else list(CAMS)), f'phase {p["index"]} start')
        if not long_demo or p['steps'] >= 30:
            for k in (1, 2):
                add(p['start_frame'] + k * p['steps'] / 3, ['cam_head'] + wrist, f'phase {p["index"]} interior')
    add(n - 1, CAMS, 'end')
    for f in range(0, n, 25):
        add(f, ['cam_head'], 'every 25 frames')
    return {f: {'cams': sorted(v['cams']), 'why': sorted(v['why'])} for f, v in sorted(want.items())}


def extract(ep_row, cam, frames, out_dir):
    """Decode the episode's segment of one camera once and keep the selected frame numbers."""
    key = CAMS[cam]
    chunk, fidx = int(ep_row[f'videos/{key}/chunk_index']), int(ep_row[f'videos/{key}/file_index'])
    t0, t1 = float(ep_row[f'videos/{key}/from_timestamp']), float(ep_row[f'videos/{key}/to_timestamp'])
    src = DATASET / 'videos' / key / f'chunk-{chunk:03d}' / f'file-{fidx:03d}.mp4'
    W, H = 640, 480
    # 0.2 s of slack: only frame numbers < episode length are ever selected
    cmd = [FFMPEG, '-hide_banner', '-loglevel', 'fatal', '-ss', f'{t0:.3f}', '-t', f'{t1 - t0 + 0.2:.3f}', '-i', str(src),
           '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-']
    want, names = set(frames), {}
    last = None
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        n, size = 0, W * H * 3
        while len(names) < len(want):
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            last = buf
            if n in want:
                name = f'f{n:04d}_{cam}.jpg'
                cv2.imwrite(str(out_dir / name), np.frombuffer(buf, np.uint8).reshape(H, W, 3), [cv2.IMWRITE_JPEG_QUALITY, 90])
                names[n] = name
            n += 1
        proc.stdout.close()
        proc.kill()
    missing = sorted(want - set(names))
    if missing and last is not None and missing[0] >= n - 1 and len(missing) <= 2:  # segment one frame short at the end
        for f in missing:
            name = f'f{f:04d}_{cam}.jpg'
            cv2.imwrite(str(out_dir / name), np.frombuffer(last, np.uint8).reshape(H, W, 3), [cv2.IMWRITE_JPEG_QUALITY, 90])
            names[f] = name
    if len(names) != len(want):
        raise RuntimeError(f'{cam}: decoded {len(names)} of {len(want)} frames (segment has {n})')
    return names


def summary_md(meta):
    L = [f"# Demo {meta['episode_index']} — {meta['task']}", '',
         f"Instruction: {meta['instruction']}", '',
         f"Length {meta['length']} frames ({meta['length'] / FPS:.1f} s at {FPS} fps). Control steps in sparse are also 25 Hz, so one demo frame = one control step.",
         '', 'Positions are sparse grasp points (world metres, same frame as sparse observations); gaps in mm (sparse jaw_gap_mm).', '',
         '## Gripper events', '',
         'A close that settles wider than commanded is holding something about that thick.', '',
         '| frames | arm | event | commanded gap mm | settled gap mm |', '|---|---|---|---|---|']
    for a in ARMS:
        for e in meta['gripper_events'][a]:
            L.append(f"| {e['start_frame']}–{e['frame']} | {a} | {e['kind']} | {e['commanded_gap_mm']} | {e.get('settled_gap_mm', '')} |")
    L += ['', '## Phases', '', '| # | frames | steps | active | moved mm (path) | rotation deg | peak m/s | ends with |',
          '|---|---|---|---|---|---|---|---|']
    for p in meta['phases']:
        act = p['active_arms']
        mv = '; '.join(f"{a[0]} {p['arms'][a]['displacement_mm']:.0f} ({p['arms'][a]['path_mm']:.0f})" for a in act)
        rt = '; '.join(f"{a[0]} {p['arms'][a]['rotation_deg']:.0f}" for a in act)
        pk = '; '.join(f"{a[0]} {p['arms'][a]['peak_speed_mps']:.2f}" for a in act)
        ev = ', '.join(f"{e['arm'][0]} {e['kind']}" for e in p['events_at_end'])
        L.append(f"| {p['index']} | {p['start_frame']}–{p['end_frame']} | {p['steps']} | {','.join(act)} | {mv} | {rt} | {pk} | {ev} |")
    L += ['', '## Key frames', '', 'Files in this folder: `fNNNN_<camera>.jpg`. Index with reasons: `frames.json`.', '']
    return '\n'.join(L) + '\n'


_DATA_CACHE = {}


def episode(task, ep_index, eps, out_root):
    row = eps[eps.episode_index == ep_index].iloc[0]
    phrase = TASKS[task][1]
    instr = list(row['tasks'])[0]
    if phrase.lower() not in instr.lower():
        raise ValueError(f'episode {ep_index} is "{instr}", not {task}')
    data_file = DATASET / 'data' / f"chunk-{int(row['data/chunk_index']):03d}" / f"file-{int(row['data/file_index']):03d}.parquet"
    d = pd.read_parquet(data_file, filters=[('episode_index', '==', ep_index)])
    d = d.sort_values('frame_index')
    state, action = np.stack(d['observation.state'].values), np.stack(d['action'].values)
    n = len(d)
    if n != int(row['length']):
        raise ValueError(f'episode {ep_index}: {n} rows, metadata says {row["length"]}')
    B = bases()
    P, Rs, events = {}, {}, {}
    for k, a in enumerate(ARMS):
        P[a], Rs[a] = fk_traj(state[:, 7 * k:7 * k + 6], B[a])
        events[a] = gripper_events(action[:, 7 * k + 6], state[:, 7 * k + 6])
    home_err = max(float(np.linalg.norm(P[a][0] - np.asarray(HOME[a][0]))) * 1000 for a in ARMS)
    ph = phases(n, P, Rs, events)
    kf = key_frames(n, ph)
    out = out_root / task / f'{ep_index:04d}'
    out.mkdir(parents=True, exist_ok=True)
    names = {}
    for cam in CAMS:
        frames = [f for f, v in kf.items() if cam in v['cams']]
        if frames:
            for f, nm in extract(row, cam, frames, out).items():
                names.setdefault(f, {})[cam] = nm
    for f in kf:
        kf[f]['files'] = names.get(f, {})
    np.savez_compressed(out / 'traj.npz', frame=np.arange(n), state=state, action=action,
                        **{f'{a}_grasp_point': P[a] for a in ARMS}, **{f'{a}_rotation': Rs[a] for a in ARMS},
                        **{f'{a}_gap_mm': np.array([jaw_gap_mm(x) for x in state[:, 7 * k + 6]]) for k, a in enumerate(ARMS)})
    meta = {'task': task, 'episode_index': int(ep_index), 'instruction': instr, 'length': n, 'fps': FPS,
            'source': {'dataset': str(DATASET), 'data_file': str(data_file)},
            'first_frame_vs_sparse_home_mm': round(home_err, 2), 'gripper_events': events, 'phases': ph,
            'n_key_frames': sum(len(v['files']) for v in kf.values())}
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    (out / 'frames.json').write_text(json.dumps({str(f): v for f, v in kf.items()}, indent=1))
    (out / 'summary.md').write_text(summary_md(meta))
    return {'task': task, 'episode': int(ep_index), 'length': n, 'phases': len(ph), 'images': meta['n_key_frames'],
            'home_err_mm': meta['first_frame_vs_sparse_home_mm']}


def _job(args):
    task, ep, out_root = args
    eps = pd.read_parquet(DATASET / 'meta/episodes/chunk-000/file-000.parquet',
                          columns=[c for c in _EP_COLS])
    return episode(task, ep, eps, Path(out_root))


_EP_COLS = ['episode_index', 'tasks', 'length', 'data/chunk_index', 'data/file_index'] + [
    f'videos/{k}/{f}' for k in CAMS.values() for f in ('chunk_index', 'file_index', 'from_timestamp', 'to_timestamp')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', default=','.join(TASKS))
    ap.add_argument('--picks', default=','.join(map(str, DEFAULT_PICKS)), help='indices within the task\'s 100 demos')
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()
    jobs = [(t, TASKS[t][0] + int(i), a.out) for t in a.tasks.split(',') for i in a.picks.split(',')]
    res = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(_job, jobs):
            print(json.dumps(r), flush=True)
            res.append(r)
    for t in sorted({r['task'] for r in res}):
        rows = [r for r in res if r['task'] == t]
        idx = Path(a.out) / t / 'INDEX.md'
        lines = [f'# {t}: preprocessed demos', '', '| episode | frames | phases | key images |', '|---|---|---|---|']
        for r in sorted(rows, key=lambda r: r['episode']):
            lines.append(f"| [{r['episode']:04d}]({r['episode']:04d}/summary.md) | {r['length']} | {r['phases']} | {r['images']} |")
        old = idx.read_text().splitlines()[4:] if idx.exists() else []
        keep = [l for l in old if not any(f"[{r['episode']:04d}]" in l for r in rows)]
        idx.write_text('\n'.join(lines[:4] + sorted(keep + lines[4:])) + '\n')


if __name__ == '__main__':
    main()
