"""Preserve the reference split by default and prepare training-only state scales."""
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd

from .data import prepare
from .joint_data import ARTIFACTS, FORMAT, _signature, _write_json, sha256, validate_joint_prepared


def research_split(frame, original_val, provenance, fraction=0.0, seed=42):
    if not 0 <= fraction < 1:
        raise ValueError('Holdout fraction must be in [0, 1)')
    identities = {}
    for line in Path(provenance).read_text().splitlines():
        item = json.loads(line)
        source = item.get('source_episode') or {}
        info = item.get('source_info') or {}
        run = source.get('run_id') or info.get('run_id')
        episode = source.get('source_episode_index', item.get('original_episode_index'))
        if run is None or episode is None:
            raise ValueError(f"Missing original trajectory identity: {item['episode_index']}")
        key = int(item['episode_index'])
        if key in identities:
            raise ValueError(f'Duplicate provenance row: {key}')
        identities[key] = (str(run), int(episode))
    grouped = {}
    for row in frame[frame.source_dataset.eq('xx')].itertuples():
        identity = identities[int(row.source_episode_index)]
        group = grouped.setdefault(identity, {'task': row.task_name, 'episodes': []})
        if group['task'] != row.task_name:
            raise ValueError('One original trajectory belongs to different tasks')
        group['episodes'].append(int(row.episode_index))
    heldout = set(int(x) for x in original_val.episode_index)
    if not set(original_val.source_dataset).issubset({'robodojo'}):
        raise ValueError('Research preparation requires the original reference-only holdout')
    for task in sorted({g['task'] for g in grouped.values()}):
        if fraction == 0:
            continue
        groups = [key for key, group in grouped.items() if group['task'] == task]
        if len(groups) < 2:
            raise ValueError(f'{task} needs at least two distinct original trajectories')
        groups.sort(key=lambda key: _signature([int(seed), task, key]))
        count = max(1, min(len(groups) - 1, math.floor(len(groups) * fraction + 0.5)))
        for key in groups[:count]:
            heldout.update(grouped[key]['episodes'])
    val = frame[frame.episode_index.isin(heldout)]
    split = dict(train_episodes=len(frame) - len(val), val_episodes=len(val),
                 held_out=[dict(episode_index=int(r.episode_index), task_name=r.task_name)
                           for r in val.itertuples()])
    split.update(seed=int(seed), added_fraction=float(fraction), original_val_episodes=len(original_val),
                 groups=[dict(identity=list(key), task=group['task'], episodes=group['episodes'],
                              split='val' if group['episodes'][0] in heldout else 'train')
                         for key, group in sorted(grouped.items())])
    return split


def position_statistics(train, media_root):
    count = 0
    total = np.zeros(6, dtype=np.float64)
    squares = np.zeros(6, dtype=np.float64)
    for row in train.itertuples():
        table = pd.read_parquet(Path(media_root) / row.parquet_path, columns=['observation.state'])
        state = np.stack(table['observation.state'])[int(row.trim_start):int(row.trim_end)]
        values = state[:, [0, 1, 2, 8, 9, 10]].astype(np.float64)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError(f'Invalid position labels: {row.parquet_path}')
        count += len(values)
        total += values.sum(0)
        squares += np.square(values).sum(0)
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - mean ** 2, 0)).clip(min=1e-4)
    return dict(format='xx_wam_mem-future-state-stats-v1', position_mean=mean.tolist(),
                position_std=std.tolist(), training_frames=count, training_episodes=len(train))


def prepare_future_state(source, provenance, output, *, fraction=0.0, seed=42):
    source, output = Path(source).resolve(), Path(output).resolve()
    provenance = Path(provenance).resolve()
    report = validate_joint_prepared(source)
    if output.exists():
        raise FileExistsError(f'Choose a fresh research data directory: {output}')
    if source in output.parents or output in source.parents:
        raise ValueError('Research output must be separate from the existing prepared data')
    frame = pd.read_csv(source / 'all.csv')
    split = research_split(frame, pd.read_csv(source / 'val.csv'), provenance, fraction, seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f'.{output.name}.', dir=output.parent) as temporary:
        stage = Path(temporary)
        _write_json(stage / 'split.json', split)
        prepared = stage / 'prepared'
        summary = prepare(source / 'all.csv', report['media_root'], source / 'dataset_stats.json',
                          prepared, stage / 'split.json')
        prompts = json.loads((prepared / 'prompts.json').read_text())
        old_prompts = json.loads((source / 'prompts.json').read_text())
        for prompt, target in prompts.items():
            destination = prepared / target
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / old_prompts[prompt], destination)
        _write_json(prepared / 'research_split.json', split)
        train = pd.read_csv(prepared / 'train.csv')
        stats = position_statistics(train, report['media_root'])
        stats['train_sha256'] = sha256(prepared / 'train.csv')
        _write_json(prepared / 'future_state_stats.json', stats)
        val = pd.read_csv(prepared / 'val.csv')
        manifest = {**report, **summary, 'format': FORMAT, 'status': 'ready',
                    'identity': {**report['identity'], 'research_split': _signature(split),
                                 'provenance': sha256(provenance)},
                    'train_frames': stats['training_frames'],
                    'val_frames': int((val.trim_end - val.trim_start).sum()),
                    'source_train_counts': {str(k): int(v) for k, v in train.groupby('source_dataset').size().items()},
                    'text_cache': dict(encoded=0, reused=len(prompts)),
                    'artifacts': {name: sha256(prepared / name) for name in ARTIFACTS},
                    'research_artifacts': {name: sha256(prepared / name) for name in
                                           ('research_split.json', 'future_state_stats.json')},
                    'text_cache_sha256': {name: sha256(prepared / name) for name in prompts.values()}}
        _write_json(prepared / 'preparation.json', manifest)
        validate_joint_prepared(prepared)
        prepared.rename(output)
    return dict(output=str(output), train=split['train_episodes'], val=split['val_episodes'],
                added_val=split['val_episodes'] - len(pd.read_csv(source / 'val.csv')),
                research_artifacts=manifest['research_artifacts'])
