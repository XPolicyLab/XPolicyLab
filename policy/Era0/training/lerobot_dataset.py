"""LeRobot-v3 RoboDojo loader implementing the existing Era0 batch contract."""

from __future__ import annotations

import glob
import json
import os
import pickle
from collections import OrderedDict

import cv2
import numpy as np
import pyarrow.parquet as pq

from .data_utils import get_history_indices, pad_vector

def _ee10_to_matrix(ee10: np.ndarray) -> np.ndarray:
    """Decode LeRobot's row-interleaved representation of the first two columns."""
    values = np.asarray(ee10[..., 3:9], dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 6:
        raise ValueError(f"Expected (T, 6) rotation features, got {values.shape}")
    col0 = np.stack([values[:, 0], values[:, 2], values[:, 4]], axis=1)
    col1 = np.stack([values[:, 1], values[:, 3], values[:, 5]], axis=1)
    col0 = col0 / np.maximum(np.linalg.norm(col0, axis=1, keepdims=True), 1e-8)
    col1 = col1 - (col0 * col1).sum(axis=1, keepdims=True) * col0
    col1 = col1 / np.maximum(np.linalg.norm(col1, axis=1, keepdims=True), 1e-8)
    return np.stack([col0, col1, np.cross(col0, col1)], axis=-1)

def _ee10_to_dual20(left: np.ndarray, right: np.ndarray, umi_coord_frame: bool) -> np.ndarray:
    """Convert absolute per-arm EE10 streams to Era0's dual-arm 20D pose state."""
    left = np.asarray(left, dtype=np.float32).copy()
    right = np.asarray(right, dtype=np.float32).copy()
    if left.ndim != 2 or right.ndim != 2 or left.shape != right.shape or left.shape[1] != 10:
        raise ValueError(f"Expected matching (T, 10) EE streams, got {left.shape}, {right.shape}")

    left_matrix = _ee10_to_matrix(left)
    right_matrix = _ee10_to_matrix(right)
    if umi_coord_frame:
        world = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=np.float32)
        local = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        left[:, :3] = left[:, :3] @ world.T
        right[:, :3] = right[:, :3] @ world.T
        left_matrix = world @ left_matrix @ local
        right_matrix = world @ right_matrix @ local

    output = np.empty((left.shape[0], 20), dtype=np.float32)
    output[:, :3] = left[:, :3]
    output[:, 3:9] = left_matrix[:, :2, :].reshape(-1, 6)
    output[:, 9] = left[:, 9]
    output[:, 10:13] = right[:, :3]
    output[:, 13:19] = right_matrix[:, :2, :].reshape(-1, 6)
    output[:, 19] = right[:, 9]
    return output

def dual20_to_relative(poses: np.ndarray) -> np.ndarray:
    """Build fixed-anchor dual-arm RT-relative actions from 20D poses."""
    poses = np.asarray(poses, dtype=np.float32)
    output = np.empty_like(poses)
    for source_start, target_start in ((0, 0), (10, 10)):
        pos = poses[:, source_start : source_start + 3]
        raw_rows = poses[:, source_start + 3 : source_start + 9].reshape(-1, 2, 3)
        matrix = np.stack([raw_rows[:, 0], raw_rows[:, 1], np.cross(raw_rows[:, 0], raw_rows[:, 1])], axis=1)
        matrix0_t = matrix[0].T
        output[:, target_start : target_start + 3] = (pos - pos[0]) @ matrix[0]
        output[:, target_start + 3 : target_start + 9] = (matrix0_t @ matrix)[:, :2, :].reshape(-1, 6)
        output[:, target_start + 9] = poses[:, source_start + 9]
    return output

def tighten_gripper_local_minima(
    grippers: np.ndarray, offset: float, min_prominence: float = 0.01,
) -> np.ndarray:
    'Lower interior valley points/plateaus in full-episode [T, 2] streams.'
    if not np.isfinite(offset) or not 0 <= offset <= 1:
        raise ValueError("gripper_local_minimum_offset must be finite and in [0, 1]")
    if not np.isfinite(min_prominence) or not 0 <= min_prominence <= 1:
        raise ValueError("gripper_local_minimum_prominence must be finite and in [0, 1]")
    targets = np.array(grippers, dtype=np.float32, copy=True)
    if targets.ndim != 2 or targets.shape[1] != 2:
        raise ValueError(f"Expected (T, 2) grippers, got {targets.shape}")
    if not np.isfinite(targets).all():
        raise ValueError("Gripper trajectory contains non-finite values")
    if offset == 0:
        return targets
    from scipy.signal import find_peaks

    for arm in range(2):
        _, valleys = find_peaks(
            -targets[:, arm], prominence=min_prominence, plateau_size=(1, None),
        )
        for start, end in zip(valleys["left_edges"], valleys["right_edges"]):
            bottom = slice(start, end + 1)
            targets[bottom, arm] = np.maximum(targets[bottom, arm] - offset, 0.0)
    return targets

def clip_normalized_command_pose_targets(actions: np.ndarray, max_abs_z: float) -> np.ndarray:
    'Bound executable normalized pose GT; retain anchor and absolute grippers.'
    corrected = actions.copy()
    np.clip(corrected[1:, :9], -max_abs_z, max_abs_z, out=corrected[1:, :9])
    np.clip(corrected[1:, 10:19], -max_abs_z, max_abs_z, out=corrected[1:, 10:19])
    return corrected

def _parse_roots(config) -> list[str]:
    values = getattr(config.dataset, "lerobot_dirs", None)
    if values is None:
        values = getattr(config.dataset, "lerobot_dir", None)
    if isinstance(values, str):
        values = [item.strip() for item in values.split(",") if item.strip()]
    if not values:
        raise ValueError("dataset.lerobot_dirs must contain at least one LeRobot-v3 root")
    roots = [os.path.abspath(str(value)) for value in values]
    if len(set(roots)) != len(roots):
        raise ValueError(f"dataset.lerobot_dirs contains duplicate roots: {roots}")
    for root in roots:
        if not os.path.isfile(os.path.join(root, "meta", "info.json")):
            raise ValueError(f"Not a LeRobot-v3 root: {root}")
    return roots

class RoboDojoLeRobotVLADataset:
    """One or more LeRobot-v3 roots exposed through the RoboDojo dataset API."""

    def __init__(self, config) -> None:
        self.roots = _parse_roots(config)
        self._camera_shapes = self._load_camera_shapes()
        self._episode_cache: OrderedDict[tuple[int, int], tuple[np.ndarray, str]] = OrderedDict()
        self._action_target_cache: dict[tuple[int, int], np.ndarray] = {}
        self._gripper_target_cache: dict[tuple[int, int], np.ndarray] = {}
        self._video_cache: OrderedDict[str, cv2.VideoCapture] = OrderedDict()

        self._video_cursor: OrderedDict[str, int] = OrderedDict()
        self._cache_capacity = 16
        self._sequential_decode_max_gap = 64
        self.episodes = self._load_episodes()
        if not self.episodes:
            raise ValueError(f"No episodes found below LeRobot roots: {self.roots}")

        self.action_type = str(config.dataset.act_type)
        if self.action_type != 'relative_chunk_ee_RT' or config.dataset.action_target_source != 'action':
            raise ValueError('This recipe requires RT-relative command action targets')
        self.umi_coord_frame = bool(getattr(config.dataset, "umi_coord_frame", False))
        if bool(getattr(config.dataset, "umi_gripper_space", False)):
            raise ValueError("LeRobot source grippers are normalized; umi_gripper_space is unsupported.")
        self.gripper_local_minimum_offset = float(
            getattr(config.dataset, "gripper_local_minimum_offset", 0.0)
        )
        self.gripper_local_minimum_prominence = float(
            getattr(config.dataset, "gripper_local_minimum_prominence", 0.01)
        )
        if not np.isfinite(self.gripper_local_minimum_offset) or not 0 <= self.gripper_local_minimum_offset <= 1:
            raise ValueError("dataset.gripper_local_minimum_offset must be finite and in [0, 1]")
        if not np.isfinite(self.gripper_local_minimum_prominence) or not 0 <= self.gripper_local_minimum_prominence <= 1:
            raise ValueError("dataset.gripper_local_minimum_prominence must be finite and in [0, 1]")
        if self.gripper_local_minimum_offset > 0:
            print(
                "[robodojo_lerobot] action GT only: lower gripper local minima "
                f"by {self.gripper_local_minimum_offset:g} in source 0-1 space, floor=0; "
                f"min prominence={self.gripper_local_minimum_prominence:g}; state unchanged"
            )
        self.downsample_rate = int(config.dataset.downsample_rate)
        self.CHUNK_SIZE = int(config.dataset.action_chunk_size)
        self.STATE_DIM = int(config.dataset.state_dim)
        self.IMG_HISORY_SIZE = int(config.dataset.img_history_size)
        self.IMG_HISTORY_INTERVAL = int(getattr(config.dataset, "img_history_interval", 1))
        self.IMG_HISTORY_SIZE_PER_VIEW = self._parse_history_per_view(config)
        if config.dataset.img_history_random_sample or not config.dataset.deterministic:
            raise ValueError('This recipe requires uniform frame sampling and fixed history intervals')
        if config.dataset.action_normalization != 'zscore':
            raise ValueError('This recipe requires z-score normalization')
        self.command_pose_clip_zscore = float(
            getattr(config.dataset, "command_pose_clip_zscore", 20.0)
        )
        if not np.isfinite(self.command_pose_clip_zscore) or self.command_pose_clip_zscore < 0:
            raise ValueError("dataset.command_pose_clip_zscore must be finite and nonnegative")
        self._clip_command_pose = self.command_pose_clip_zscore > 0
        self._load_norm_stats(str(config.dataset.mean_std_path), config.dataset.mean_std_chunk_slice)
        self.deterministic_index = [
            (episode_index, step)
            for episode_index, episode in enumerate(self.episodes)
            for step in range(int(episode['length']))
        ]

    def _load_camera_shapes(self) -> list[dict[str, tuple[int, int, int]]]:
        shapes = []
        for root in self.roots:
            with open(os.path.join(root, "meta", "info.json")) as handle:
                features = json.load(handle)["features"]
            root_shapes = {}
            for camera in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
                feature = features[f"observation.images.{camera}"]
                channels, height, width = (int(value) for value in feature["shape"])
                if channels != 3 or height <= 0 or width <= 0:
                    raise ValueError(f"Invalid RGB camera shape in {root}: {camera}={feature['shape']}")
                root_shapes[camera] = (height, width, channels)
            shapes.append(root_shapes)
        return shapes

    def _load_episodes(self) -> list[dict]:
        episodes = []
        columns = ["episode_index", "tasks", "length", "data/chunk_index", "data/file_index"]
        for root_index, root in enumerate(self.roots):
            paths = sorted(glob.glob(os.path.join(root, "meta", "episodes", "chunk-*", "file-*.parquet")))
            if not paths:
                raise ValueError(f"No episode metadata below {root}/meta/episodes")
            count = 0
            for path in paths:
                for row in pq.read_table(path, columns=columns).to_pylist():
                    episodes.append({
                        "root_index": root_index,
                        "episode_id": int(row["episode_index"]),
                        "instruction": str(row["tasks"][0]) if row["tasks"] else "",
                        "length": int(row["length"]),
                        "data_chunk": int(row["data/chunk_index"]),
                        "data_file": int(row["data/file_index"]),
                    })
                    count += 1
            print(f"[robodojo_lerobot] discovered root={root} episodes={count}")
        return episodes

    def _parse_history_per_view(self, config):
        values = getattr(config.dataset, "img_history_size_per_view", None)
        if isinstance(values, str):
            values = [part.strip() for part in values.split(",") if part.strip()]
        parsed = tuple(int(value) for value in values)
        if len(parsed) != 3 or any(value < 1 for value in parsed) or max(parsed) != self.IMG_HISORY_SIZE:
            raise ValueError("dataset.img_history_size_per_view must be three positive values with max=img_history_size")
        return parsed

    def _load_norm_stats(self, path: str, chunk_slice) -> None:
        if not os.path.isfile(path):
            raise ValueError(f"Pretrained model normalization statistics not found: {path}")
        with open(path, "rb") as handle:
            info = pickle.load(handle)
        try:
            self.qpos_mean = np.asarray(info["qpos_mean"], dtype=np.float32)
            self.qpos_std = np.asarray(info["qpos_std"], dtype=np.float32)
            rel_mean = np.asarray(info["action_mean"], dtype=np.float32)
            rel_std = np.asarray(info["action_std"], dtype=np.float32)
        except KeyError as exc:
            raise ValueError(f"Invalid LeRobot norm stats {path}: missing {exc.args[0]}") from exc
        if chunk_slice is not None:
            rel_mean, rel_std = rel_mean[:int(chunk_slice)], rel_std[:int(chunk_slice)]
        if rel_mean.shape[0] < self.CHUNK_SIZE or self.qpos_mean.shape != (20,):
            raise ValueError("LeRobot norm stats have incompatible state or action dimensions")
        self.act_mean, self.act_std = rel_mean[:self.CHUNK_SIZE], rel_std[:self.CHUNK_SIZE]

    def __len__(self):
        return len(self.deterministic_index)

    def _episode_arrays(self, episode: dict) -> tuple[np.ndarray, str]:
        key = (episode["root_index"], episode["episode_id"])
        cached = self._episode_cache.get(key)
        if cached is not None:
            self._episode_cache.move_to_end(key)
            return cached
        root = self.roots[episode["root_index"]]
        path = os.path.join(root, "data", f"chunk-{episode['data_chunk']:03d}", f"file-{episode['data_file']:03d}.parquet")
        columns = ["observation.ee_state_left", "observation.ee_state_right",
                   "action_ee10_left", "action_ee10_right"]
        missing = set(columns) - set(pq.read_schema(path).names)
        if missing:
            raise ValueError(f"Missing required command GT columns in {path}: {sorted(missing)}")
        table = pq.read_table(path, columns=columns)
        left = np.asarray(table["observation.ee_state_left"].to_pylist(), dtype=np.float32)
        right = np.asarray(table["observation.ee_state_right"].to_pylist(), dtype=np.float32)
        poses = _ee10_to_dual20(left, right, self.umi_coord_frame)
        targets = _ee10_to_dual20(
            np.asarray(table["action_ee10_left"].to_pylist(), dtype=np.float32),
            np.asarray(table["action_ee10_right"].to_pylist(), dtype=np.float32),
            self.umi_coord_frame,
        )
        if targets.shape != poses.shape or not np.isfinite(targets).all():
            raise ValueError(f"Invalid action EE targets: {path}")
        self._action_target_cache[key] = targets
        if self.gripper_local_minimum_offset > 0:
            self._gripper_target_cache[key] = tighten_gripper_local_minima(
                targets[:, (9, 19)], self.gripper_local_minimum_offset,
                self.gripper_local_minimum_prominence,
            )
        cached = (poses, episode["instruction"])
        self._episode_cache[key] = cached
        while len(self._episode_cache) > self._cache_capacity:
            old_key, _ = self._episode_cache.popitem(last=False)
            self._gripper_target_cache.pop(old_key, None)
            self._action_target_cache.pop(old_key, None)
        return cached

    def _video_frame(self, episode: dict, camera: str, index: int):
        root = self.roots[episode["root_index"]]
        path = os.path.join(root, "videos", f"observation.images.{camera}", f"chunk-{episode['data_chunk']:03d}", f"file-{episode['data_file']:03d}.mp4")
        capture = self._video_cache.get(path)
        if capture is None:
            capture = cv2.VideoCapture(path)
            if not capture.isOpened():
                capture.release()
                return None
            self._video_cache[path] = capture
            while len(self._video_cache) > self._cache_capacity * 3:
                old_path, old = self._video_cache.popitem(last=False)
                self._video_cursor.pop(old_path, None)
                old.release()
        else:
            self._video_cache.move_to_end(path)

        index = int(index)
        previous = self._video_cursor.get(path)
        if (
            previous is not None
            and previous >= 0
            and index > previous
            and index - previous <= self._sequential_decode_max_gap
        ):

            ok = True
            frame = None
            for _ in range(index - previous):
                ok, frame = capture.read()
                if not ok:
                    break
            if not ok:

                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = capture.read()
        else:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
        self._video_cursor[path] = index if ok else -1
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None

    def get_item(self, index):
        episode_index, step_id = self.deterministic_index[int(index) % len(self.deterministic_index)]
        return self.parse_episode(self.episodes[episode_index], step_id)

    def parse_episode(self, episode: dict, forced_step_id: int):
        poses, instruction = self._episode_arrays(episode)
        num_steps = poses.shape[0]
        step_id = int(forced_step_id)
        if step_id < 0 or step_id >= num_steps:
            raise ValueError(f"Invalid frame {step_id} for LeRobot episode {episode['episode_id']}")
        offsets = np.arange(self.CHUNK_SIZE, dtype=np.int64) * self.downsample_rate
        action_indices = np.minimum(step_id + np.maximum(offsets - self.downsample_rate, 0), num_steps - 1)
        key = (episode['root_index'], episode['episode_id'])
        action_poses = self._action_target_cache[key][action_indices]
        if getattr(self, "gripper_local_minimum_offset", 0.0) > 0:
            action_poses[:, (9, 19)] = self._gripper_target_cache[key][action_indices]
        action_poses[0] = poses[step_id]
        actions = dual20_to_relative(action_poses)
        state = (poses[step_id:step_id + 1] - self.qpos_mean) / (self.qpos_std + 1e-8)
        actions = (actions - self.act_mean) / (self.act_std + 1e-8)
        if self._clip_command_pose:
            actions = clip_normalized_command_pose_targets(actions, self.command_pose_clip_zscore)

        K = self.IMG_HISORY_SIZE
        raw_interval = self.IMG_HISTORY_INTERVAL * self.downsample_rate
        cams = ("cam_high", "cam_left_wrist", "cam_right_wrist")
        views, masks = [], []
        for camera, view_k in zip(cams, self.IMG_HISTORY_SIZE_PER_VIEW):
            view, decoded_mask = self._images_for_camera(episode, step_id, view_k, camera)
            if view_k < K:
                view = np.concatenate([np.zeros((K - view_k, *view.shape[1:]), dtype=view.dtype), view], axis=0)
            views.append(view)
            valid = np.asarray([(step_id - (view_k - 1 - slot) * raw_interval) >= 0 for slot in range(view_k)], dtype=bool)
            valid &= decoded_mask
            masks.append(np.concatenate([np.zeros(K - view_k, dtype=bool), valid]))

        result = {
            "meta": {"#steps": num_steps, "step_id": step_id, "instruction": instruction},
            "state": pad_vector(state, self.STATE_DIM),
            "actions": pad_vector(actions, self.STATE_DIM),
            "cam_high": views[0], "cam_high_mask": masks[0],
            "cam_left_wrist": views[1], "cam_left_wrist_mask": masks[1],
            "cam_right_wrist": views[2], "cam_right_wrist_mask": masks[2],
        }
        return result

    def _images_for_camera(self, episode, step_id, history_size, camera):
        interval = self.IMG_HISTORY_INTERVAL * self.downsample_rate
        indices = get_history_indices(step_id, history_size, interval)

        decoded = {
            index: self._video_frame(episode, camera, index)
            for index in dict.fromkeys(indices)
        }
        images = [decoded[index] for index in indices]
        decoded_mask = np.asarray([image is not None for image in images], dtype=bool)
        available = [image for image in images if image is not None]
        if not available:

            shape = self._camera_shapes[episode["root_index"]][camera]
            print(
                f"[robodojo_lerobot] all history frames failed: "
                f"root={self.roots[episode['root_index']]} episode={episode['episode_id']} "
                f"camera={camera} chunk={episode['data_chunk']} file={episode['data_file']} "
                f"frames={indices}",
                flush=True,
            )
            return np.zeros((history_size, *shape), dtype=np.uint8), decoded_mask
        return np.stack([image if image is not None else available[0] for image in images]), decoded_mask
