#!/usr/bin/env python3
'Convert official aligned HDF5 to LeRobot v3.'
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import fcntl
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from XPolicyLab.utils.process_data import decode_image_bit

CAMERA_ALIASES = {
    "observation.images.cam_high": "cam_head",
    "observation.images.cam_left_wrist": "cam_left_wrist",
    "observation.images.cam_right_wrist": "cam_right_wrist",
}

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')

def moments(array):
    return dict(min=array.min(axis=0), max=array.max(axis=0),
                mean=array.mean(axis=0), std=array.std(axis=0), count=len(array))

def add_moments(total, key, part):
    if key not in total:
        total[key] = {k: np.asarray(v, dtype=np.float64).copy() for k, v in part.items()}
        return
    old = total[key]
    count = old['count'] + part['count']
    delta = part['mean'] - old['mean']
    variance = (old['std'] ** 2 * old['count'] + part['std'] ** 2 * part['count']
                + delta ** 2 * old['count'] * part['count'] / count) / count
    old['mean'] += delta * part['count'] / count
    old['std'] = np.sqrt(np.maximum(variance, 0))
    old['min'] = np.minimum(old['min'], part['min'])
    old['max'] = np.maximum(old['max'], part['max'])
    old['count'] = count

def episode_path(kind, episode, suffix):
    return Path(kind) / f'chunk-{episode // 1000:03d}' / f'file-{episode % 1000:03d}.{suffix}'

FIX_MARKER = 'shift_drop_first_drop_last+rgb_jpeg'
EE_KEYS = ('observation.ee_state_left', 'observation.ee_state_right',
           'action_ee10_left', 'action_ee10_right')

def require(condition, message):
    if not condition:
        raise ValueError(message)

def atomic_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    write_json(temporary, value)
    temporary.replace(path)

def atomic_parquet(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    pq.write_table(table, temporary)
    temporary.replace(path)

def text(value):
    return value.decode('utf-8') if isinstance(value, bytes) else str(value)

def camera_frame(value):
    raw = bytes(value).rstrip(b'\0')
    require(b'XPL-RGB1' in raw, 'Missing official RGB JPEG marker')
    image = decode_image_bit(raw)
    require(image.ndim == 3 and image.shape[-1] == 3, 'Expected RGB image')
    return raw, (image.shape[1], image.shape[0])

def ee10(poses, gripper):
    poses = np.asarray(poses, dtype=np.float64)
    require(poses.ndim == 2 and poses.shape[1] == 7, 'Expected xyz+wxyz poses')
    q = poses[:, 3:]
    require(np.isfinite(poses).all() and np.all(np.linalg.norm(q, axis=1) > 1e-8),
            'Invalid/nonfinite quaternion; no silent identity replacement')
    matrix = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()

    result = np.concatenate([poses[:, :3], matrix[:, :, :2].reshape(-1, 6),
                             np.asarray(gripper).reshape(-1, 1)], axis=1)
    return result.astype(np.float32)

def arrays_from_hdf5(handle):
    result = {}
    for group, key in [('state', 'observation.state'), ('action', 'action')]:
        result[key] = np.concatenate([handle[f'{group}/{side}_{field}'][:]
                                      for side in ('left', 'right')
                                      for field in ('arm_joint_states', 'ee_joint_states')], axis=1).astype(np.float32)
        for side in ('left', 'right'):
            target = f'observation.ee_state_{side}' if group == 'state' else f'action_ee10_{side}'
            result[target] = ee10(handle[f'{group}/{side}_ee_poses'][:],
                                  handle[f'{group}/{side}_ee_joint_states'][:])
    length = len(result['action'])
    require(length > 0, 'Empty episode')
    for key, array in result.items():
        width = 14 if key in ('action', 'observation.state') else 10
        require(array.shape == (length, width) and np.isfinite(array).all(),
                f'Invalid numeric shape/values: {key}: {array.shape}')
    return result

def check_resume(stage, summary, crf=None):
    manifest = json.loads((stage / 'conversion_manifest.json').read_text())
    for key in ('source', 'output', 'episodes', 'tasks', 'fps',
                'task_episode_counts', 'frame_shift', 'color', 'action', 'rot6d',
                'instructions', 'image_statistics'):
        require(manifest.get(key) == summary[key], f'Resume configuration mismatch: {key}')
    if 'job_plan_sha256' in manifest:
        require(manifest['job_plan_sha256'] == summary['job_plan_sha256'],
                'Resume job plan/source file identity changed')
    if crf is not None:
        require(manifest.get('h264_crf') == crf, 'Resume CRF differs from existing videos')

def feature_info(width, height, fps):
    joint_names = [name for side in ('left', 'right')
                   for name in [*(f'{side}_joint_{i}' for i in range(6)), f'{side}_gripper']]
    ee_names = ['x', 'y', 'z', *(f'rot6d_{i}' for i in range(6)), 'gripper']
    features = {key: dict(dtype='float32', shape=[14], names=[joint_names])
                for key in ('observation.state', 'action')}
    features.update({key: dict(dtype='float32', shape=[10], names=[ee_names]) for key in EE_KEYS})
    for camera in CAMERA_ALIASES:
        features[camera] = dict(dtype='video', shape=[3, height, width],
            names=['channels', 'height', 'width'], info={
                'video.height': height, 'video.width': width, 'video.codec': 'h264',
                'video.pix_fmt': 'yuv420p', 'video.is_depth_map': False,
                'video.fps': fps, 'video.channels': 3, 'has_audio': False})
    features['timestamp'] = dict(dtype='float32', shape=[1], names=None)
    features.update({key: dict(dtype='int64', shape=[1], names=None)
                     for key in ('frame_index', 'episode_index', 'index', 'task_index')})
    return dict(codebase_version='v3.0', robot_type='unified_robot', chunks_size=1000,
                data_files_size_in_mb=1, video_files_size_in_mb=10, fps=fps, features=features,
                data_path='data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet',
                video_path='videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4')


def plan(source, output, tasks=None, limit=None, resume=False):
    source = source.resolve(strict=True)
    output = output.resolve()
    require(source != output and source not in output.parents and output not in source.parents,
            'Output must be separate from the HDF5 source')
    require(not output.exists(), f'Refusing existing output: {output}')
    stage = output.with_name(output.name + '.building')
    if resume:
        require(stage.is_dir(), f'No staging directory to resume: {stage}')
    else:
        require(not stage.exists(), 'Staging directory already exists; use --resume to recover it')
    paths = sorted(source.glob('*/arx_x5/data/episode_*.hdf5'))
    all_tasks = {p.relative_to(source).parts[0] for p in paths}
    if tasks:
        require(set(tasks) <= all_tasks, f'Unknown tasks: {set(tasks) - all_tasks}')
        paths = [p for p in paths if p.relative_to(source).parts[0] in tasks]
    if limit is not None:
        require(limit > 0, 'Episode limit must be positive')
        paths = paths[:limit]
    require(paths, f'No arx_x5 simulation episodes under {source}')

    headers = {}
    for path in paths:
        task = path.relative_to(source).parts[0]
        if task in headers:
            continue
        with h5py.File(path, 'r') as handle:
            require(text(handle.attrs.get('fix_obs_shift_rgb', '')) == FIX_MARKER,
                    f'Missing official alignment fix marker: {path}')
            fps = int(handle['additional_info/frequency'][()])
            require(fps > 0, f'Invalid FPS: {path}')
            sizes = [camera_frame(handle[f'vision/{camera}/colors'][0])[1]
                     for camera in CAMERA_ALIASES.values()]
            require(len(set(sizes)) == 1, f'Camera sizes differ: {path}')
            headers[task] = dict(instruction=text(handle['instruction'][()]),
                                 fps=fps, size=sizes[0])
    require(len({h['fps'] for h in headers.values()}) == 1, 'Mixed frame rates')
    require(len({h['size'] for h in headers.values()}) == 1, 'Mixed image sizes')
    instructions = [headers[t]['instruction'] for t in sorted(headers)]
    require(len(set(instructions)) == len(instructions), 'Tasks share instruction text')
    task_ids = {name: i for i, name in enumerate(sorted(headers))}
    jobs = [dict(path=str(path), relative=str(path.relative_to(source)),
                 episode_index=i, task_name=path.relative_to(source).parts[0],
                 task_index=task_ids[path.relative_to(source).parts[0]],
                 **headers[path.relative_to(source).parts[0]]) for i, path in enumerate(paths)]
    width, height = jobs[0]['size']
    schema = feature_info(width, height, jobs[0]['fps'])
    features = schema['features']
    summary = dict(source=str(source), output=str(output), episodes=len(jobs),
                   tasks=len(headers), fps=jobs[0]['fps'],
                   task_episode_counts=dict(sorted(Counter(j['task_name'] for j in jobs).items())),
                   frame_shift='none: source already officially aligned',
                   color='standard RGB JPEG -> H264; no channel swap',
                   action='recorded action group; raw gripper; native coordinates',
                   rot6d='first two matrix columns, row-interleaved',
                   instructions='copied from HDF5 without rewriting',
                   image_statistics='nominal [0,1], mean/std=0.5')
    identities = []
    for job in jobs:
        stat = Path(job['path']).stat()
        identities.append(dict(job, source_size=stat.st_size, source_mtime_ns=stat.st_mtime_ns))
    identity = dict(jobs=identities, features=features)
    summary['job_plan_sha256'] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if resume:
        check_resume(stage, summary)
        summary['resume_inventory'] = dict(
            parquet_files=sum(1 for _ in (stage/'data').glob('chunk-*/file-*.parquet')),
            video_files=sum(1 for _ in (stage/'videos').glob('*/chunk-*/file-*.mp4')),
            note='Inventory only; workers validate source arrays and video packets before reuse')
    return jobs, schema, summary

def probe_video(target, fps, size, length, *, count_packets=False):
    cmd = ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
           'stream=nb_frames,nb_read_packets,width,height,avg_frame_rate,codec_name,pix_fmt',
           '-of', 'json']
    if count_packets:
        cmd.append('-count_packets')
    result = subprocess.run([*cmd, str(target)], capture_output=True, text=True, check=True)
    require(not result.stderr.strip(), f'Video read errors: {target}: {result.stderr}')
    streams = json.loads(result.stdout)['streams']
    require(len(streams) == 1, f'Expected one video stream: {target}')
    stream = streams[0]
    require(int(stream['nb_frames']) == length and (stream['width'], stream['height']) == tuple(size)
            and Fraction(stream['avg_frame_rate']) == fps and stream['codec_name'] == 'h264'
            and stream['pix_fmt'] == 'yuv420p', f'Video metadata mismatch: {target}')
    if count_packets:
        require(int(stream['nb_read_packets']) == length, f'Incomplete video packet stream: {target}')

def reusable_video(target, job, length):
    if not target.is_file():
        return False
    try:
        probe_video(target, job['fps'], job['size'], length, count_packets=True)
        return True
    except (ValueError, KeyError, OSError, subprocess.SubprocessError):
        return False

def encode_video(dataset, target, fps, size, length, threads, crf):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.stem + '.partial.mp4')
    cmd = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error',
           '-y',
           '-threads', '1', '-f', 'image2pipe', '-vcodec', 'mjpeg',
           '-framerate', str(fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
           '-preset', 'fast', '-crf', str(crf), '-pix_fmt', 'yuv420p',
           '-threads', str(threads), '-g', '25', '-movflags', '+faststart', str(temporary)]
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=errors)
        try:
            for value in dataset:
                raw, frame_size = camera_frame(value)
                require(frame_size == tuple(size), 'Image dimensions changed inside episode')
                proc.stdin.write(raw)
            proc.stdin.close()
            code = proc.wait()
        except BaseException as exc:
            proc.kill()
            proc.wait()
            try:
                proc.stdin.close()
            except OSError:
                pass
            errors.seek(0)
            detail = errors.read().decode(errors='replace')
            raise RuntimeError(f'Encoding {target} failed: {detail}') from exc
        errors.seek(0)
        require(code == 0, f'ffmpeg failed: {errors.read().decode(errors="replace")}')
    probe_video(temporary, fps, size, length, count_packets=True)
    temporary.replace(target)

def worker(job, stage, threads, crf, resume=False):
    stage = Path(stage)
    eid = job['episode_index']
    reused_videos = 0
    with h5py.File(job['path'], 'r') as handle:
        require(text(handle.attrs.get('fix_obs_shift_rgb', '')) == FIX_MARKER,
                f'Missing official fix marker: {job["path"]}')
        require(text(handle['instruction'][()]) == job['instruction'],
                f'Inconsistent instruction: {job["path"]}')
        require(int(handle['additional_info/frequency'][()]) == job['fps'], 'Mixed FPS')
        arrays = arrays_from_hdf5(handle)
        length = len(arrays['action'])
        for camera, alias in CAMERA_ALIASES.items():
            data = handle[f'vision/{alias}/colors']
            require(len(data) == length, f'Video/numeric lengths differ: {job["path"]}/{alias}')
            target = stage / episode_path(f'videos/{camera}', eid, 'mp4')
            if resume and reusable_video(target, job, length):
                reused_videos += 1
            else:
                encode_video(data, target, job['fps'], job['size'], length, threads, crf)
    target = stage / episode_path('data', eid, 'parquet')
    target.parent.mkdir(parents=True, exist_ok=True)

    arrays.update(timestamp=np.arange(length, dtype=np.float32) / job['fps'],
                  frame_index=np.arange(length, dtype=np.int64),
                  episode_index=np.full(length, eid, dtype=np.int64),
                  task_index=np.full(length, job['task_index'], dtype=np.int64))
    reused_parquet = False
    if resume and target.is_file():
        try:
            table = pq.read_table(target)
            reused_parquet = table.num_rows == length and all(
                key in table.column_names and np.array_equal(np.asarray(table[key].to_pylist()), value)
                for key, value in arrays.items())
        except (ValueError, OSError, pa.ArrowException):
            pass
    if not reused_parquet:
        table = pa.table({k: pa.array(v.tolist(), type=pa.list_(pa.float32())) if v.ndim == 2
                          else pa.array(v) for k, v in arrays.items()})
        atomic_parquet(table, target)
    return eid, length, reused_videos, int(reused_parquet)

def run(jobs, schema, summary, workers, threads, crf, resume=False):
    require(workers > 0 and threads > 0 and 0 <= crf <= 51, 'Invalid encoder/worker options')
    require(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'ffmpeg and ffprobe required')
    encoders = subprocess.check_output(['ffmpeg', '-hide_banner', '-encoders'], stderr=subprocess.STDOUT)
    require(b'libx264' in encoders, 'ffmpeg lacks libx264 encoder')
    output = Path(summary['output'])
    require(not output.exists(), f'Refusing existing output: {output}')
    stage = output.with_name(output.name + '.building')
    if resume:
        check_resume(stage, summary, crf)
    else:
        stage.mkdir(parents=True, exist_ok=False)
    with (stage / '.conversion.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('Another converter is using this staging directory') from exc

        require(not output.exists(), f'Refusing existing output: {output}')
        if resume:
            check_resume(stage, summary, crf)
        _run_stage(jobs, schema, summary, workers, threads, crf, resume, stage, output)

def _run_stage(jobs, schema, summary, workers, threads, crf, resume, stage, output):
    summary.update(workers=workers, encoder_threads=threads, h264_crf=crf)
    atomic_json(stage / 'conversion_manifest.json', dict(summary, status='building'))
    from functools import partial
    process = partial(worker, stage=str(stage), threads=threads, crf=crf, resume=resume)
    rows, totals, frame_offset = [], {}, 0
    reused_videos = reused_parquets = 0
    (stage / 'meta').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool, (stage / 'meta/source_episodes.jsonl').open('w') as records:

        for eid, length, video_reuse, parquet_reuse in pool.map(process, jobs):
            reused_videos += video_reuse
            reused_parquets += parquet_reuse
            job = jobs[eid]
            path = stage / episode_path('data', eid, 'parquet')
            table = pq.read_table(path)
            index = pa.array(np.arange(frame_offset, frame_offset + length, dtype=np.int64))
            if 'index' in table.column_names:
                table = table.set_column(table.schema.get_field_index('index'), 'index', index)
            else:
                table = table.append_column('index', index)
            atomic_parquet(table, path)
            require(pq.ParquetFile(path).metadata.num_rows == length, f'Parquet length mismatch: {path}')
            row = dict(episode_index=eid, tasks=[job['instruction']], length=length,
                       dataset_from_index=frame_offset, dataset_to_index=frame_offset + length)
            row.update({'data/chunk_index': eid // 1000, 'data/file_index': eid % 1000,
                        'meta/episodes/chunk_index': eid // 1000, 'meta/episodes/file_index': 0})
            for key in table.column_names:
                value = np.asarray(table[key].to_pylist(), dtype=np.float64).reshape(length, -1)
                part = moments(value)
                add_moments(totals, key, part)
                for name, stat in part.items():
                    row[f'stats/{key}/{name}'] = int(stat) if name == 'count' else stat.tolist()
            for camera in CAMERA_ALIASES:
                prefix = f'videos/{camera}'
                row.update({prefix + '/chunk_index': eid // 1000, prefix + '/file_index': eid % 1000,
                            prefix + '/from_timestamp': 0., prefix + '/to_timestamp': length / job['fps']})
                image_stats = dict(min=np.zeros((3, 1, 1)), max=np.ones((3, 1, 1)),
                                   mean=np.full((3, 1, 1), .5), std=np.full((3, 1, 1), .5), count=length)
                add_moments(totals, camera, image_stats)
                for name, stat in image_stats.items():
                    row[f'stats/{camera}/{name}'] = int(stat) if name == 'count' else stat.tolist()
            rows.append(row)
            records.write(json.dumps(dict(lerobot_episode_index=eid, task_name=job['task_name'],
                                          task_index=job['task_index'],
                                          source_relative_path=job['relative'], frames=length,
                                          source_fix_obs_shift_rgb=FIX_MARKER)) + '\n')
            records.flush()
            frame_offset += length
            if (eid + 1) % 10 == 0 or eid + 1 == len(jobs):
                print(f'Converted {eid + 1}/{len(jobs)} episodes; {frame_offset} frames; '
                      f'reused {reused_videos} videos / {reused_parquets} parquet payloads', flush=True)
    for start in range(0, len(rows), 1000):
        target = stage / 'meta/episodes' / f'chunk-{start // 1000:03d}/file-000.parquet'
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_parquet(pa.Table.from_pylist(rows[start:start + 1000]), target)
    tasks = {j['task_index']: j['instruction'] for j in jobs}
    import pandas as pd
    task_table = pd.DataFrame({'task_index': list(tasks)}, index=list(tasks.values()))
    atomic_parquet(pa.Table.from_pandas(task_table), stage / 'meta/tasks.parquet')
    stats = {k: {name: [int(v)] if name == 'count' else v.tolist() for name, v in part.items()}
             for k, part in totals.items()}
    atomic_json(stage / 'meta/stats.json', stats)
    info = dict(schema)
    info.update(total_episodes=len(jobs), total_frames=frame_offset, total_tasks=len(tasks),
                chunks_size=1000, fps=jobs[0]['fps'], splits={'train': f'0:{len(jobs)}'},
                data_path='data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet',
                video_path='videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4')
    for camera in CAMERA_ALIASES:
        info['features'][camera]['info'].update({'video.codec': 'h264', 'video.fps': jobs[0]['fps']})
    atomic_json(stage / 'meta/info.json', info)
    atomic_json(stage / 'conversion_manifest.json', dict(summary, status='complete', total_frames=frame_offset,
                reused_videos=reused_videos, reused_parquet_payloads=reused_parquets,
                numeric_statistics='population min/max/mean/std; no estimated quantiles'))
    require(not output.exists(), f'Output appeared during conversion: {output}')
    stage.rename(output)
    print(f'Published {output}', flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--encoder-threads', type=int, default=2)
    parser.add_argument('--crf', type=int, default=18)
    parser.add_argument('--tasks', nargs='+')
    parser.add_argument('--limit-episodes', type=int)
    parser.add_argument('--run', action='store_true', help='Perform conversion (default: read-only preview)')
    parser.add_argument('--resume', action='store_true', help='Reuse validated parts in an existing .building directory')
    args = parser.parse_args()
    jobs, schema, summary = plan(args.input_dir, args.output_dir,
                                     args.tasks, args.limit_episodes, resume=args.resume)
    print(json.dumps(dict(summary, mode='convert' if args.run else 'preview'), indent=2))
    if args.run:
        run(jobs, schema, summary, args.workers, args.encoder_threads, args.crf, resume=args.resume)

if __name__ == '__main__':
    main()
