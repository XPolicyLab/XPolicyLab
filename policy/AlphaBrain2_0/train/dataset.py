from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

try:
    from ..src.geometry import encode_actions, encode_state, load_norm_stats, train_episode_range
    from ..src.modules.vlm import build_vlm_inputs
    from ..src.vision import CAMERAS, DEFAULT_AUG_CONFIG, history_indices, prepare_views
except ImportError:
    from src.geometry import encode_actions, encode_state, load_norm_stats, train_episode_range
    from src.modules.vlm import build_vlm_inputs
    from src.vision import CAMERAS, DEFAULT_AUG_CONFIG, history_indices, prepare_views

VIDEO_KEYS = tuple(f"observation.images.{cam}" for cam in CAMERAS)


def _drop_history_state(seed: int, sample_id: int, occurrence: int, rate: float) -> bool:
    if rate <= 0.0:
        return False
    digest = hashlib.blake2b(
        f"history_state_dropout:{seed}:{sample_id}:{occurrence}".encode("utf-8"),
        digest_size=8,
    ).digest()
    return (int.from_bytes(digest, "little") / float(1 << 64)) < rate


class _VideoCache:
    """Per-worker LRU cache of open video decoders (TorchCodec preferred, PyAV fallback)."""

    def __init__(self, backend: str = "auto", max_open: int = 512) -> None:
        self.max_open = max_open
        if backend == "auto":
            try:
                import torchcodec.decoders  # noqa: F401
                backend = "torchcodec"
            except Exception:
                backend = "pyav"
        self.backend = backend
        self._decoders: OrderedDict[str, Any] = OrderedDict()

    def _get_torchcodec(self, path: str):
        from torchcodec.decoders import VideoDecoder

        if path in self._decoders:
            self._decoders.move_to_end(path)
            return self._decoders[path]
        dec = VideoDecoder(path, device="cpu", seek_mode="approximate", num_ffmpeg_threads=1)
        self._decoders[path] = dec
        if len(self._decoders) > self.max_open:
            self._decoders.popitem(last=False)
        return dec

    def decode_frames(self, video_path: Path, timestamps_s: list[float], fps: float) -> list[torch.Tensor]:
        path_str = str(video_path)
        if self.backend == "torchcodec":
            dec = self._get_torchcodec(path_str)
            vid_fps = dec.metadata.average_fps or fps
            frame_indices = [max(0, round(ts * vid_fps)) for ts in timestamps_s]
            max_idx = max(0, int(dec.metadata.num_frames) - 1) if dec.metadata.num_frames else None
            if max_idx is not None:
                frame_indices = [min(i, max_idx) for i in frame_indices]
            batch = dec.get_frames_at(frame_indices).data  # [N, 3, H, W] uint8
            return [batch[i] for i in range(batch.shape[0])]

        import av

        wanted = [max(0, round(ts * fps)) for ts in timestamps_s]
        unique_wanted = sorted(set(wanted))
        decoded: dict[int, torch.Tensor] = {}
        with av.open(path_str) as container:
            stream = container.streams.video[0]
            stream.thread_count = 1
            time_base = float(stream.time_base)
            avg_rate = float(stream.average_rate) if stream.average_rate else fps
            for target_idx in unique_wanted:
                target_sec = target_idx / avg_rate
                if target_sec > 0:
                    container.seek(max(0, int((target_sec - 0.5) / time_base)), stream=stream, backward=True)
                best_frame = None
                best_diff = float("inf")
                for frame in container.decode(video=0):
                    if frame.pts is None:
                        continue
                    cur_sec = float(frame.pts * time_base)
                    cur_idx = round(cur_sec * avg_rate)
                    diff = abs(cur_idx - target_idx)
                    if diff < best_diff:
                        best_diff = diff
                        best_frame = frame.to_ndarray(format="rgb24")
                    if cur_idx >= target_idx:
                        break
                if best_frame is None:
                    raise RuntimeError(f"Failed to decode frame {target_idx} from {path_str}")
                decoded[target_idx] = torch.from_numpy(np.ascontiguousarray(best_frame)).permute(2, 0, 1).contiguous()
        return [decoded[i] for i in wanted]


class LeRobotV3Dataset(Dataset):
    def __init__(
        self,
        dataset_root: str | Path,
        norm_stats_path: str | Path,
        *,
        action_horizon: int = 50,
        augment: bool = True,
        aug_config: dict[str, Any] | None = None,
        history_state_dropout: float = 0.15,
        seed: int = 42,
        video_backend: str = "auto",
        max_episodes: int | None = None,
    ) -> None:
        self.root = Path(dataset_root).resolve()
        self.stats = load_norm_stats(norm_stats_path)
        self.action_horizon = int(action_horizon)
        self.augment = bool(augment)
        self.seed = int(seed)
        self.history_state_dropout = float(history_state_dropout)
        self.aug_config = dict(DEFAULT_AUG_CONFIG if aug_config is None else aug_config)
        self.aug_config["seed"] = self.seed
        self.video_backend = video_backend
        self._video_cache: _VideoCache | None = None
        self._epoch = 0

        info = json.loads((self.root / "meta/info.json").read_text(encoding="utf-8"))
        self.fps = float(info.get("fps", 30.0))
        self.data_path_tpl = str(info["data_path"])
        self.video_path_tpl = str(info["video_path"])

        self.tasks_by_index = self._load_tasks()
        self.episodes = self._load_episodes(train_episode_range(info), max_episodes=max_episodes)
        self._load_numeric_tables()

        self.index_ep: list[int] = []
        self.index_step: list[int] = []
        for ep_pos, ep in enumerate(self.episodes):
            self.index_ep.extend([ep_pos] * ep["length"])
            self.index_step.extend(range(ep["length"]))

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def _load_tasks(self) -> dict[int, str]:
        tasks_pq = self.root / "meta/tasks.parquet"
        if tasks_pq.is_file():
            tbl = pq.read_table(tasks_pq)
            cols = set(tbl.column_names)
            if "task_index" in cols and "task" in cols:
                return {int(i): str(t) for i, t in zip(tbl["task_index"].to_pylist(), tbl["task"].to_pylist(), strict=True)}
        tasks_jsonl = self.root / "meta/tasks.jsonl"
        if tasks_jsonl.is_file():
            out = {}
            for line in tasks_jsonl.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    out[int(row["task_index"])] = str(row["task"])
            return out
        return {}

    def _load_episodes(self, split: range, *, max_episodes: int | None) -> list[dict[str, Any]]:
        ep_files = sorted((self.root / "meta/episodes").glob("chunk-*/file-*.parquet"))
        if not ep_files:
            raise FileNotFoundError(f"No LeRobot v3.0 episode metadata parquet files under {self.root / 'meta/episodes'}")
        episodes: list[dict[str, Any]] = []
        for path in ep_files:
            tbl = pq.read_table(path)
            rows = tbl.to_pylist()
            for row in rows:
                ep_idx = int(row["episode_index"])
                if ep_idx not in split:
                    continue
                videos = {}
                for vkey in VIDEO_KEYS:
                    c_idx = int(row[f"videos/{vkey}/chunk_index"])
                    f_idx = int(row[f"videos/{vkey}/file_index"])
                    v_rel = self.video_path_tpl.format(video_key=vkey, chunk_index=c_idx, file_index=f_idx)
                    videos[vkey] = {
                        "path": self.root / v_rel,
                        "from_timestamp": float(row[f"videos/{vkey}/from_timestamp"]),
                    }
                episodes.append(
                    {
                        "episode_index": ep_idx,
                        "data_chunk": int(row["data/chunk_index"]),
                        "data_file": int(row["data/file_index"]),
                        "length": int(row["length"]),
                        "videos": videos,
                    }
                )
        episodes.sort(key=lambda e: e["episode_index"])
        if max_episodes is not None:
            episodes = episodes[: int(max_episodes)]
        return episodes

    def _load_numeric_tables(self) -> None:
        needed_files = sorted({(ep["data_chunk"], ep["data_file"]) for ep in self.episodes})
        ep_map = {ep["episode_index"]: ep for ep in self.episodes}
        cols = [
            "episode_index",
            "frame_index",
            "timestamp",
            "task_index",
            "observation.state",
            "action",
            "observation.state_ee",
            "action_ee",
        ]
        for chunk_idx, file_idx in needed_files:
            rel = self.data_path_tpl.format(chunk_index=chunk_idx, file_index=file_idx)
            tbl = pq.read_table(self.root / rel, columns=cols)
            ep_ids = np.asarray(tbl["episode_index"].to_pylist(), dtype=np.int64).reshape(-1)
            frame_ids = np.asarray(tbl["frame_index"].to_pylist(), dtype=np.int64).reshape(-1)
            timestamps = np.asarray(tbl["timestamp"].to_pylist(), dtype=np.float64).reshape(-1)
            task_ids = np.asarray(tbl["task_index"].to_pylist(), dtype=np.int64).reshape(-1)
            states = np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float32)
            actions = np.asarray(tbl["action"].to_pylist(), dtype=np.float32)
            state_ees = np.asarray(tbl["observation.state_ee"].to_pylist(), dtype=np.float32)
            action_ees = np.asarray(tbl["action_ee"].to_pylist(), dtype=np.float32)

            unique_eps = np.unique(ep_ids)
            for eid in unique_eps:
                ep = ep_map.get(int(eid))
                if ep is None:
                    continue
                mask = ep_ids == eid
                order = np.argsort(frame_ids[mask])
                ep["timestamps"] = timestamps[mask][order]
                ep["task_indices"] = task_ids[mask][order]
                ep["state"] = states[mask][order]
                ep["action"] = actions[mask][order]
                ep["state_ee"] = state_ees[mask][order]
                ep["action_ee"] = action_ees[mask][order]
                ep["length"] = len(order)

    def _get_cache(self) -> _VideoCache:
        if self._video_cache is None:
            self._video_cache = _VideoCache(backend=self.video_backend)
        return self._video_cache

    def __len__(self) -> int:
        return len(self.index_ep)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ep_pos = self.index_ep[idx]
        step = self.index_step[idx]
        ep = self.episodes[ep_pos]
        history = np.asarray(history_indices(step), dtype=np.int64)
        end = min(ep["length"], step + self.action_horizon)

        unique_steps, inverse = np.unique(history, return_inverse=True)
        rel_timestamps = ep["timestamps"][unique_steps]

        cache = self._get_cache()
        views_camera_major: list[torch.Tensor] = []
        for vkey in VIDEO_KEYS:
            vinfo = ep["videos"][vkey]
            abs_ts = [float(ts) + vinfo["from_timestamp"] for ts in rel_timestamps]
            unique_frames = cache.decode_frames(vinfo["path"], abs_ts, self.fps)
            views_camera_major.extend(unique_frames[int(p)] for p in inverse)

        images = prepare_views(
            views_camera_major,
            step=step,
            augment=self.augment,
            aug_config=self.aug_config,
            sample_id=idx,
            occurrence=self._epoch,
        )

        hist_joint = ep["state"][history]       # [8, 14]
        hist_ee = ep["state_ee"][history]       # [8, 16]
        norm_state, state_mask = encode_state(hist_joint, hist_ee, self.stats)
        state_valid = state_mask.any(axis=-1).copy()
        if self.augment and _drop_history_state(self.seed, idx, self._epoch, self.history_state_dropout):
            state_valid[1:7] = False
        state_rel_time = ((history - step) / self.fps).astype(np.float32)

        n_valid = end - step
        target_joint = np.zeros((self.action_horizon, 14), dtype=np.float32)
        target_ee = np.zeros((self.action_horizon, 16), dtype=np.float32)
        valid_steps = np.zeros(self.action_horizon, dtype=bool)
        target_joint[:n_valid] = ep["action"][step:end]
        target_ee[:n_valid] = ep["action_ee"][step:end]
        if n_valid < self.action_horizon:
            target_ee[n_valid:] = ep["action_ee"][end - 1]
        valid_steps[:n_valid] = True

        anchor_ee = ep["state_ee"][step]
        norm_action, action_mask = encode_actions(
            target_joint, target_ee, anchor_ee, self.stats, valid=valid_steps
        )

        task_idx = int(ep["task_indices"][step])
        return {
            "images": images,
            "instruction": self.tasks_by_index[task_idx],
            "state": norm_state,
            "state_relative_time": state_rel_time,
            "state_valid": state_valid,
            "action": norm_action,
            "action_mask": action_mask,
        }


class LeRobotVLMCollator:
    """Collate LeRobot samples and run Qwen3-VL image/video preprocessing inside DataLoader workers."""

    def __init__(self, processor_dir: str | Path, prompt_template: str = "{instruction}", use_fast: bool = True) -> None:
        self.processor_dir = str(processor_dir)
        self.prompt_template = str(prompt_template)
        self.use_fast = bool(use_fast)
        self._processor: Any | None = None

    def _get_processor(self) -> Any:
        if self._processor is None:
            from transformers import AutoProcessor

            self._processor = AutoProcessor.from_pretrained(
                self.processor_dir,
                use_fast=self.use_fast,
                local_files_only=True,
            )
            self._processor.tokenizer.padding_side = "left"
        return self._processor

    def __call__(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        turns = []
        for s in samples:
            text = self.prompt_template.replace("{instruction}", s["instruction"])
            turns.append([{"type": "image", "image": v} for v in s["images"]] + [{"type": "text", "text": text}])
        vlm_inputs = build_vlm_inputs(self._get_processor(), turns)
        return {
            "vlm_inputs": vlm_inputs,
            "state": torch.as_tensor(np.stack([s["state"] for s in samples]), dtype=torch.float32),
            "state_relative_time": torch.as_tensor(np.stack([s["state_relative_time"] for s in samples]), dtype=torch.float32),
            "state_valid": torch.as_tensor(np.stack([s["state_valid"] for s in samples]), dtype=torch.bool),
            "actions": torch.as_tensor(np.stack([s["action"] for s in samples]), dtype=torch.float32),
            "action_mask": torch.as_tensor(np.stack([s["action_mask"] for s in samples]), dtype=torch.bool),
        }
