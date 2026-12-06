"""Prepare native RoboDojo HDF5 demonstrations and their causal MR0 memory."""
import argparse
from bisect import bisect_right
from collections import deque
from dataclasses import asdict
import itertools
import json
import os
from pathlib import Path
import tempfile

import h5py
import numpy as np
from torch.utils.data import Dataset

from XPolicyLab.utils.process_data import decode_image_bit, get_robot_state_schema, pack_robot_state
from .deploy import CAMERAS, FPS, STRIDE
from .model import _normalize_state
from .runtime_config import install_paths


def rgb(dataset, frame):
    value = dataset[frame]
    if not (isinstance(value, np.ndarray) and value.ndim == 3):
        value = decode_image_bit(value)
    if value.dtype != np.uint8 or value.shape != (480, 640, 3):
        raise ValueError(f'{dataset.name}[{frame}] must be native 640x480 RGB')
    return value


def read_vectors(episode, group, robot_info):
    fields = {}
    for key, width in get_robot_state_schema('joint', robot_info, 'dataset').items():
        values = np.asarray(episode[group][key], dtype=np.float32)
        if width == 1 and values.ndim == 1:
            values = values[:, None]
        fields[key] = values
    packed = pack_robot_state({group: fields}, 'joint', robot_info, 'dataset', group)
    if packed.ndim != 2 or not np.isfinite(packed).all():
        raise ValueError(f'{episode.filename}: invalid {group} values')
    return packed


def instruction(episode):
    for key in ('instruction', 'instructions'):
        if key in episode:
            value = episode[key].asstr()[()]
            if isinstance(value, str) and value.lstrip().startswith('['):
                value = json.loads(value)
            if isinstance(value, str):
                value = [value]
            for entry in value:
                if isinstance(entry, str) and entry.strip():
                    return entry.strip()
    raise ValueError(f'{episode.filename}: missing instruction')


def completed_memory(head_camera, teacher):
    from starVLA.cdlam_teacher import center_crop_resize
    from starVLA.lam_memory import LAMMemoryBank

    bank = LAMMemoryBank(window_sec=3)
    previous = deque(maxlen=STRIDE)
    pairs, ends, rows = [], [], []
    for frame in range(len(head_camera)):
        current = center_crop_resize(rgb(head_camera, frame))
        if len(previous) == STRIDE:
            pairs.append((previous[0], current))
            ends.append(frame)
        previous.append(current)
        if pairs and (len(pairs) == teacher.batch_size or frame + 1 == len(head_camera)):
            for end, latent in zip(ends, teacher.encode(pairs), strict=True):
                bank.append(end, latent)
                if end % FPS == 0:
                    rows.append(bank.select(end)['features'][-1])
            pairs.clear()
            ends.clear()
    return np.asarray(rows, dtype=np.float32).reshape(-1, 32)


def prepare_index(files, output, teacher, robot_info):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.NamedTemporaryFile(dir=output.parent) as tmp:
        with h5py.File(tmp.name, 'w') as index:
            lengths = []
            for i, path in enumerate(files):
                with h5py.File(path, 'r') as episode:
                    hz = episode.get('additional_info/frequency')
                    if hz is not None and float(hz[()]) != FPS:
                        raise ValueError(f'{path}: MR0 requires 25 Hz demonstrations')
                    state = read_vectors(episode, 'state', robot_info)
                    actions = read_vectors(episode, 'action', robot_info)
                    cameras = [episode[f'vision/{name}/colors'] for name in CAMERAS]
                    if not len(state) or state.shape != actions.shape or any(len(c) != len(state) for c in cameras):
                        raise ValueError(f'{path}: inconsistent state, action or camera lengths')
                    for camera in cameras:
                        rgb(camera, 0)
                    group = index.create_group(str(i))
                    group.attrs['source'] = str(path.resolve())
                    group.attrs['instruction'] = instruction(episode)
                    group['state'], group['action'] = state, actions
                    group['memory'] = completed_memory(cameras[0], teacher)
                    lengths.append(len(state))
            if not lengths:
                raise ValueError('No matching HDF5 demonstrations')
            index['lengths'] = lengths
        os.link(tmp.name, output)


class Demonstrations(Dataset):
    def __init__(self, index, config, statistics):
        from starVLA.visual_history import VisualHistoryConfig

        self.index = index
        with h5py.File(index, 'r') as handle:
            self.ends = np.cumsum(handle['lengths'][:])
        self.spec = VisualHistoryConfig.from_data_config(config['datasets']['vla_data'])
        self.memory_seconds = config['datasets']['vla_data']['lam_memory']['window_sec']
        self.horizon = config['framework']['action_model']['action_horizon']
        self.stats = statistics['new_embodiment']

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, item):
        from starVLA.memory_inputs import VIEWS
        from starVLA.visual_history import image_metadata

        episode_id = bisect_right(self.ends, item)
        frame = int(item - (self.ends[episode_id - 1] if episode_id else 0))
        with h5py.File(self.index, 'r') as index:
            episode = index[str(episode_id)]
            lang = episode.attrs['instruction']
            with h5py.File(episode.attrs['source'], 'r') as source:
                cameras = [source[f'vision/{c}/colors'] for c in CAMERAS]
                images = [rgb(cameras[0], i) for i in self.spec.indices(frame, FPS)]
                images.extend(rgb(c, frame) for c in cameras)
            state = _normalize_state(episode['state'][frame], self.stats['state'])[None, :]
            target = episode['action'][frame:frame + self.horizon]
            seconds = frame // FPS
            start = max(0, seconds - self.memory_seconds)
            memory = dict(features=episode['memory'][start:seconds], current_time_sec=frame / FPS,
                          end_times_sec=np.arange(start + 1, seconds + 1, dtype=np.float32),
                          window_sec=self.memory_seconds)
        stats = self.stats['action']
        low, high = np.asarray(stats['q01']), np.asarray(stats['q99'])
        mask = np.asarray(stats.get('mask', np.ones_like(low)), dtype=bool)
        span = np.where(high == low, 1, high - low)
        target = np.clip(np.where(mask, 2 * (target - low) / span - 1, target), -1, 1)
        actions = np.zeros((self.horizon, target.shape[1]), dtype=np.float32)
        actions[:len(target)] = target
        return dict(image=images, image_metas=image_metadata(self.spec, frame, FPS, VIEWS),
                    visual_history=asdict(self.spec), lam_memory=memory, state=state, lang=lang,
                    action=actions, valid_steps=np.arange(self.horizon) < len(target))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--assets', required=True, type=Path)
    parser.add_argument('--task', help='Select one task directory (default: all)')
    parser.add_argument('--limit', type=int, help='Maximum number of episodes')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    paths = install_paths(args.assets)
    from starVLA.cdlam_teacher import OnlineTeacher
    from XPolicyLab.utils.process_data import get_robot_action_dim_info

    files = sorted(args.data_root.glob('*/arx_x5/data/*.hdf5'))
    files = (p for p in files if args.task is None or p.parents[2].name == args.task)
    selected = list(itertools.islice(files, args.limit))
    if not selected:
        parser.error(f'No matching task/arx_x5/data/*.hdf5 under {args.data_root}')
    teacher = OnlineTeacher(paths['teacher_code'], paths['teacher'])
    prepare_index(selected, args.output, teacher, get_robot_action_dim_info('arx_x5'))
    print(f'Prepared {len(selected)} episodes in {args.output}')


if __name__ == '__main__':
    main()
