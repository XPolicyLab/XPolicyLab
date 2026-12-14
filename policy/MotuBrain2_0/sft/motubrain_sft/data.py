"""Indexed windows over immutable local episode files, without materializing images."""

from bisect import bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
from importlib import import_module
from itertools import accumulate
from pathlib import Path
import warnings

import numpy as np

from .profiles import action_targets, render_prompt
from .readers.common import read_json
from .window import action_grid, critical_density, history_indices, offsets, stepped_span, window_count


READERS = {
    "xpolicylab-hdf5": "xpolicylab_hdf5", "robotwin-hdf5": "robotwin_hdf5",
    "mbdf": "mbdf", "lerobot": "lerobot",
}


def episode_records(data_format, root):
    root = Path(root).resolve(strict=True)
    if data_format == "lerobot":
        from .readers.lerobot import episodes

        roots = [root] if (root / "meta/info.json").is_file() else [
            path.parent.parent for path in sorted(root.rglob("meta/info.json"))
        ]
        return [
            dict(path=str(subset), index=index, length=record["length"])
            for subset in roots for index, record in sorted(episodes(subset).items())
        ]
    if data_format == "mbdf":
        paths = [path.parent for path in sorted(root.rglob("state.pt"))]
    else:
        paths = [root] if root.is_file() else sorted({*root.rglob("*.hdf5"), *root.rglob("*.h5")})
    return [dict(path=str(path)) for path in paths]


class Windows:
    def __init__(self, manifest, recipe, profile):
        self.manifest = manifest
        self.recipe = recipe
        self.profile = profile
        self.video_offsets, self.action_offsets = offsets(recipe)
        self.action_grid = action_grid(recipe)
        self.views = [view.get("source", view["name"]) for view in profile["views"]]
        self.reader_name = READERS[manifest["format"]]
        self.records = manifest["episodes"]
        self.anchor_stride = manifest["anchor_stride"]
        self.segments = []
        self.segment_starts = []
        counts = []
        by_task, by_episode = defaultdict(list), defaultdict(list)
        for number, record in enumerate(self.records):
            starts = {}
            previous_end = -1
            for segment in record.get("segments", [dict(start=0, end=record["length"] - 1, instruction=None)]):
                start, end = segment["start"], segment["end"]
                if not previous_end < start <= end < record["length"]:
                    raise ValueError(f"Unordered/overlapping caption segments or invalid rows: {record['path']}")
                previous_end = end
                count = window_count(start, end, self.video_offsets, self.anchor_stride)
                if count:
                    position = len(self.segments)
                    by_task[record.get("task")].append(position)
                    by_episode[number].append(position)
                    starts[start] = position
                    self.segments.append((number, segment))
                    counts.append(count)
            self.segment_starts.append((list(starts), list(starts.values())))
        self.ends = [0, *accumulate(counts)]
        if not self.ends or not self.ends[-1]:
            raise ValueError("Dataset contains no usable caption windows")
        self.task_groups = tuple(by_task.values())
        self.task_ends = [np.cumsum([counts[i] for i in group]) for group in self.task_groups]
        sampling = recipe.get("sampling", {})
        self.episode_groups = tuple(by_episode.values()) if sampling.get("sample_unit") == "episode" else ()
        self.task_probs = None
        if sampling.get("balance_tasks") or sampling.get("task_weights"):
            if None in by_task:
                raise ValueError("Task balancing needs a task name for each episode")
            weights = np.array([sampling.get("task_weights", {}).get(task, sampling.get("default_task_weight", 1.0))
                                for task in by_task], dtype=np.float64)
            if not np.isfinite(weights).all() or np.any(weights <= 0):
                raise ValueError("Task sampling weights must be finite and positive")
            self.task_probs = weights / weights.sum()
        self.critical = sampling.get("critical_phase")
        if self.critical:
            if not 0 <= self.critical["mixture"] <= 1 or self.critical["density_cap"] < 1 or self.critical["protected_prefix"] < 1:
                raise ValueError("Invalid critical-phase mixture, density cap or protected prefix")
            if not all("critical_events" in record for record in self.records):
                warnings.warn("Missing critical-event annotations: using uniform within-segment sampling for those episodes",
                              stacklevel=2)
            if any(record.get("critical_events") and record.get("fps") not in (None, self.critical["fps"])
                   for record in self.records):
                raise ValueError("Critical-event rows must use the recipe's native video FPS")
            if not any(record.get("critical_events") for record in self.records):
                self.critical = None
        self.reweighted = self.task_probs is not None or bool(self.critical or self.episode_groups)

    @classmethod
    def load(cls, path, recipe, profile):
        return cls(read_json(path), recipe, profile)

    @lru_cache(maxsize=4)
    def open_episode(self, number):
        record = self.records[number]
        index = [record["index"]] if "index" in record else []
        reader = import_module(f".readers.{self.reader_name}", __package__)
        options = {**self.manifest["options"], **record.get("reader_options", {})}
        return reader.open_episode(record["path"], self.recipe, options, *index)

    def __len__(self):
        return self.ends[-1]

    def locate(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        position = bisect_right(self.ends, index) - 1
        number, segment = self.segments[position]
        anchor = segment["start"] + (index - self.ends[position]) * self.anchor_stride
        return number, int(anchor)

    @lru_cache(maxsize=256)
    def _critical_cdf(self, position):
        number, segment = self.segments[position]
        if segment["end"] - segment["start"] < self.video_offsets[-1]:
            return None  # Only full windows participate in critical resampling.
        events = self.records[number].get("critical_events", ())
        count = self.ends[position + 1] - self.ends[position]
        anchors = segment["start"] + np.arange(count) * self.anchor_stride
        density = critical_density(anchors, segment["end"], self.action_grid, events, self.critical)
        return None if np.all(density == 1) else np.cumsum(density)

    def resample(self, index, rng):
        if self.task_probs is not None:
            task = rng.choice(len(self.task_groups), p=self.task_probs)
            ends = self.task_ends[task]
            local = rng.integers(ends[-1])
            entry = bisect_right(ends, local)
            position = self.task_groups[task][entry]
            index = self.ends[position] + local - (ends[entry - 1] if entry else 0)
        elif self.episode_groups:
            positions = self.episode_groups[rng.integers(len(self.episode_groups))]
            index = rng.integers(self.ends[positions[0]], self.ends[positions[-1] + 1])
        if self.critical:
            position = bisect_right(self.ends, index) - 1
            cdf = self._critical_cdf(position)
            if cdf is not None:
                index = self.ends[position] + bisect_right(cdf, rng.random() * cdf[-1])
        return int(index)

    def segment(self, number, anchor):
        starts, positions = self.segment_starts[number]
        return self.segments[positions[bisect_right(starts, anchor) - 1]][1]

    def action_rows(self, number, anchor):
        segment = self.segment(number, anchor)
        span = stepped_span(segment["start"], segment["end"], self.video_offsets)
        return np.rint(anchor + np.minimum(self.action_grid, span)).astype(int)

    def labels(self, number, anchor):
        episode = self.open_episode(number)
        rows = self.action_rows(number, anchor)
        return action_targets(self.profile, episode.action[rows], episode.action_valid[rows],
                              episode.state[anchor], episode.state_valid[anchor], episode.camera(anchor))

    def prompt(self, number, anchor):
        instruction = self.segment(number, anchor)["instruction"]
        if instruction is None:
            instruction = self.open_episode(number).caption(anchor)
        return render_prompt(self.recipe["prompt_template"], instruction)

    def pixels(self, number, anchor):
        episode = self.open_episode(number)
        history = history_indices(self.profile.get("sparse_history"), anchor)
        segment = self.segment(number, anchor)
        span = stepped_span(segment["start"], segment["end"], self.video_offsets)
        main = (anchor + np.minimum(self.video_offsets, span)).tolist()
        # Decode the union once, including repeated episode-start history frames.
        rows = sorted(set(main + history))
        remap = {row: index for index, row in enumerate(rows)}
        clips = {name: episode.read_frames(name, rows) for name in self.views}
        current = {name: value[[remap[row] for row in main]] for name, value in clips.items()}
        past = {name: value[[remap[row] for row in history]] for name, value in clips.items()}
        return current, past if history else None, self.prompt(number, anchor)


def make_manifest(data_format, root, recipe, *, dataset_id, options, anchor_stride=1,
                  episodes=None, events=None):
    if anchor_stride < 1:
        raise ValueError("anchor_stride must be positive")
    root = Path(root).resolve(strict=True)
    records = episode_records(data_format, root)
    if not records:
        raise ValueError(f"No {data_format} episodes found at {root}")
    reader = import_module(f".readers.{READERS[data_format]}", __package__)
    indexed = []
    accepted_keys = set()
    coverage = np.zeros(55, dtype=bool)
    metadata_root = root if root.is_dir() else root.parent
    task_instructions = recipe.get("sampling", {}).get("task_instructions", {})
    for record in records:
        path = Path(record["path"])
        key = path.relative_to(metadata_root).as_posix()
        index = [record["index"]] if "index" in record else []
        if index:
            key += f"#{index[0]}"
        if episodes is not None and key not in episodes:
            continue
        accepted_keys.add(key)
        sidecar = path / "sft_episode.json" if path.is_dir() else path.with_suffix(".sft.json")
        entry = read_json(sidecar) if not index and sidecar.is_file() else {}
        entry.update((episodes or {}).get(key, {}))
        reader_options = {}
        if entry.get("segments"):
            reader_options["instruction"] = entry["segments"][0]["instruction"]
        episode = reader.open_episode(path, recipe, {**reader_options, **options}, *index)
        path_task = next((part for part in reversed(path.parts) if part.startswith("task_")), path.parent.name)
        task = entry.get("task", episode.task or path_task)
        segments = entry.get("segments", episode.segments)
        if task_instructions and task not in task_instructions:
            raise ValueError(f"{key}: supply a known task via --episodes-json: {', '.join(task_instructions)}")
        if task_instructions and "instruction" not in options:
            segments = [{**segment, "instruction": task_instructions[task]} for segment in segments]
        record.update(length=len(episode), segments=segments, task=task)
        if reader_options and "instruction" not in options:
            record["reader_options"] = reader_options
        coverage |= episode.action_valid.any(axis=0)
        if "fps" in entry or episode.fps is not None:
            record["fps"] = entry.get("fps", episode.fps)
        if key in (events or {}) or "critical_events" in entry:
            intervals = (events or {}).get(key, entry.get("critical_events"))
            if any(not (type(lo) is int and type(hi) is int and 0 <= lo < hi <= len(episode))
                   for lo, hi in intervals):
                raise ValueError(f"{key}: critical events must be half-open native frame intervals")
            record["critical_events"] = intervals
        indexed.append(record)
    if not indexed or (episodes is not None and len(indexed) != len(episodes)):
        raise ValueError("Episode metadata keys do not match the selected dataset")
    if events and events.keys() - accepted_keys:
        raise ValueError("Critical-event metadata keys do not match the selected dataset")
    reference_counts = recipe.get("sampling", {}).get("reference_task_counts")
    if reference_counts and Counter(record["task"] for record in indexed) != reference_counts:
        warnings.warn("Episode counts differ from the reference run; this is a public/custom dataset adaptation",
                      stacklevel=2)
    return dict(format=data_format, dataset_id=dataset_id, options=options,
                anchor_stride=anchor_stride, episodes=indexed, label_coverage=coverage.tolist())
