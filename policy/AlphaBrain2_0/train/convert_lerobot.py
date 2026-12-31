#!/usr/bin/env python3
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import re
from typing import Any

import av
import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from XPolicyLab.utils.process_data import decode_image_bit

VIDEO_KEYS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)


_CONFIG_DIR_PREFIXES = ("aloha", "demo_", "arx_", "piper", "franka", "tianji")


def _read_instruction(path: Path) -> str:
    episode_dir = path.parent.parent
    candidates = (
        episode_dir / "instruction" / f"{path.stem}.json",
        episode_dir / "instructions" / f"{path.stem}.json",
        path.with_suffix(".json"),
    )
    annotation = next((p for p in candidates if p.is_file()), None)
    if annotation is None:
        raise FileNotFoundError(
            f"Missing instruction JSON for {path} (checked 'instruction/' and 'instructions/' under {episode_dir})"
        )
    choices = json.loads(annotation.read_text(encoding="utf-8")).get("seen")
    if isinstance(choices, list):
        for text in choices:
            if isinstance(text, str) and text.strip():
                return text.strip()
    raise ValueError(f"Missing training instruction in {annotation}")


def _infer_task_name(path: Path) -> str:
    if path.parent.name == "data" and len(path.parents) >= 3:
        sub = path.parents[1].name
        if sub.startswith(_CONFIG_DIR_PREFIXES):
            return path.parents[2].name
        return sub
    return path.parent.name


def _decode_camera_sequence(dataset: h5py.Dataset) -> np.ndarray:
    raw = dataset[()]
    if isinstance(raw, np.ndarray) and raw.ndim == 4 and raw.shape[-1] == 3 and raw.dtype == np.uint8:
        return raw
    decoded = decode_image_bit(raw)
    arr = np.asarray(decoded, dtype=np.uint8)
    if arr.ndim == 3:
        arr = arr[None]
    return arr


def _read_xpolicylab_hdf5(path: Path) -> dict[str, Any]:
    with h5py.File(path, "r") as f:
        s = f["state"]
        left_arm = np.asarray(s["left_arm_joint_states"], dtype=np.float32)
        left_grip = np.asarray(s["left_ee_joint_states"], dtype=np.float32).reshape(-1, 1)
        right_arm = np.asarray(s["right_arm_joint_states"], dtype=np.float32)
        right_grip = np.asarray(s["right_ee_joint_states"], dtype=np.float32).reshape(-1, 1)
        left_ee = np.asarray(s["left_ee_poses"], dtype=np.float32)
        right_ee = np.asarray(s["right_ee_poses"], dtype=np.float32)

        state = np.concatenate([left_arm, left_grip, right_arm, right_grip], axis=-1)
        state_ee = np.concatenate([left_ee, left_grip, right_ee, right_grip], axis=-1)

        if "action" in f and "left_arm_joint_states" in f["action"]:
            a = f["action"]
            a_left = np.asarray(a["left_arm_joint_states"], dtype=np.float32)
            a_lgrip = np.asarray(a["left_ee_joint_states"], dtype=np.float32).reshape(-1, 1)
            a_right = np.asarray(a["right_arm_joint_states"], dtype=np.float32)
            a_rgrip = np.asarray(a["right_ee_joint_states"], dtype=np.float32).reshape(-1, 1)
            action = np.concatenate([a_left, a_lgrip, a_right, a_rgrip], axis=-1)
            if "left_ee_poses" in a and "right_ee_poses" in a:
                a_lee = np.asarray(a["left_ee_poses"], dtype=np.float32)
                a_ree = np.asarray(a["right_ee_poses"], dtype=np.float32)
                action_ee = np.concatenate([a_lee, a_lgrip, a_ree, a_rgrip], axis=-1)
            else:
                action_ee = np.concatenate([state_ee[1:], state_ee[-1:]], axis=0)
        else:
            action = np.concatenate([state[1:], state[-1:]], axis=0)
            action_ee = np.concatenate([state_ee[1:], state_ee[-1:]], axis=0)

        v = f["vision"]
        cam_high = _decode_camera_sequence(v["cam_head"]["colors"])
        cam_left = _decode_camera_sequence(v["cam_left_wrist"]["colors"])
        cam_right = _decode_camera_sequence(v["cam_right_wrist"]["colors"])

        fps = int(f["additional_info"]["frequency"][()]) if "additional_info" in f and "frequency" in f["additional_info"] else 30

    n = min(len(state), len(action), len(cam_high), len(cam_left), len(cam_right))
    return {
        "state": state[:n],
        "action": action[:n],
        "state_ee": state_ee[:n],
        "action_ee": action_ee[:n],
        "videos": {
            VIDEO_KEYS[0]: cam_high[:n],
            VIDEO_KEYS[1]: cam_left[:n],
            VIDEO_KEYS[2]: cam_right[:n],
        },
        "fps": fps,
    }


def _read_robotwin_raw_hdf5(path: Path) -> dict[str, Any]:
    with h5py.File(path, "r") as f:
        joint = np.asarray(f["joint_action"]["vector"], dtype=np.float32)
        left_grip = joint[:, 6:7]
        right_grip = joint[:, 13:14]
        left_ee = np.asarray(f["endpose"]["left_endpose"], dtype=np.float32)
        right_ee = np.asarray(f["endpose"]["right_endpose"], dtype=np.float32)
        ee = np.concatenate([left_ee, left_grip, right_ee, right_grip], axis=-1)

        obs = f["observation"]
        cam_high = _decode_camera_sequence(obs["head_camera"]["rgb"])
        cam_left = _decode_camera_sequence(obs["left_camera"]["rgb"])
        cam_right = _decode_camera_sequence(obs["right_camera"]["rgb"])

        n = min(len(joint), len(ee), len(cam_high), len(cam_left), len(cam_right)) - 1
        if n <= 0:
            raise ValueError(f"Episode too short in {path}")

    return {
        "state": joint[:n],
        "action": joint[1 : n + 1],
        "state_ee": ee[:n],
        "action_ee": ee[1 : n + 1],
        "videos": {
            VIDEO_KEYS[0]: cam_high[:n],
            VIDEO_KEYS[1]: cam_left[:n],
            VIDEO_KEYS[2]: cam_right[:n],
        },
        "fps": 30,
    }


def read_episode_hdf5(path: Path) -> dict[str, Any]:
    with h5py.File(path, "r") as f:
        is_xpl = "vision" in f and "state" in f
    instruction = _read_instruction(path)
    episode = _read_xpolicylab_hdf5(path) if is_xpl else _read_robotwin_raw_hdf5(path)
    episode["task_name"] = _infer_task_name(path)
    episode["instruction"] = instruction
    return episode


def encode_mp4_rgb(frames: np.ndarray, out_path: Path, fps: int = 30) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = int(frames.shape[1]), int(frames.shape[2])
    with av.open(str(out_path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "fast"}
        stream.time_base = Fraction(1, fps)
        for idx, rgb in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
            frame.pts = idx
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _episode_sort_key(path: Path) -> tuple[str, bool, int, str]:
    match = re.search(r"(\d+)$", path.stem)
    return (str(path.parent), match is None, int(match.group(1)) if match else 0, path.name)


def _discover_episodes(input_dirs: list[Path], task_config: str | None = None) -> list[Path]:
    """Discover HDF5 episode files under the given file(s) or directory tree(s)."""
    files: set[Path] = set()
    for root in input_dirs:
        if not root.exists():
            raise FileNotFoundError(f"Input path does not exist: {root}")
        if root.is_file():
            if root.suffix.lower() in (".h5", ".hdf5"):
                files.add(root.resolve())
            continue
        for path in root.rglob("*.h*"):
            if path.is_file() and path.suffix.lower() in (".h5", ".hdf5"):
                resolved = path.resolve()
                if task_config and task_config not in resolved.parts:
                    continue
                files.add(resolved)
    return sorted(files, key=_episode_sort_key)


def _limit_episodes_per_task(hdf5_files: list[Path], max_episodes: int) -> list[Path]:
    if max_episodes <= 0:
        raise ValueError(f"max_episodes must be positive, got {max_episodes}")
    limited: list[Path] = []
    counts: dict[str, int] = {}
    for path in hdf5_files:
        task = _infer_task_name(path)
        count = counts.get(task, 0)
        if count < max_episodes:
            limited.append(path)
            counts[task] = count + 1
    return limited


def convert_directory(
    input_dirs: list[Path],
    output_dir: Path,
    max_episodes: int | None = None,
    fps: int = 30,
    task_config: str | None = None,
) -> None:
    hdf5_files = _discover_episodes(input_dirs, task_config=task_config)
    if max_episodes is not None:
        hdf5_files = _limit_episodes_per_task(hdf5_files, max_episodes)
    if not hdf5_files:
        raise FileNotFoundError(f"No HDF5 episodes found in {[str(p) for p in input_dirs]}")

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "meta/episodes/chunk-000").mkdir(parents=True, exist_ok=True)
    (output_dir / "data/chunk-000").mkdir(parents=True, exist_ok=True)

    task_to_idx: dict[str, int] = {}
    ep_rows: list[dict[str, Any]] = []
    global_idx = 0
    video_hw: tuple[int, int] | None = None

    for ep_idx, h5_path in enumerate(hdf5_files):
        ep = read_episode_hdf5(h5_path)
        n = len(ep["state"])
        instr = ep["instruction"]
        if instr not in task_to_idx:
            task_to_idx[instr] = len(task_to_idx)
        task_idx = task_to_idx[instr]

        table = pa.table(
            {
                "observation.state": pa.array(ep["state"].tolist(), type=pa.list_(pa.float32(), 14)),
                "action": pa.array(ep["action"].tolist(), type=pa.list_(pa.float32(), 14)),
                "observation.state_ee": pa.array(ep["state_ee"].tolist(), type=pa.list_(pa.float32(), 16)),
                "action_ee": pa.array(ep["action_ee"].tolist(), type=pa.list_(pa.float32(), 16)),
                "timestamp": pa.array(np.arange(n, dtype=np.float32) / float(fps), type=pa.float32()),
                "frame_index": pa.array(np.arange(n, dtype=np.int64), type=pa.int64()),
                "episode_index": pa.array(np.full(n, ep_idx, dtype=np.int64), type=pa.int64()),
                "index": pa.array(np.arange(global_idx, global_idx + n, dtype=np.int64), type=pa.int64()),
                "task_index": pa.array(np.full(n, task_idx, dtype=np.int64), type=pa.int64()),
            }
        )
        pq.write_table(table, output_dir / f"data/chunk-000/file-{ep_idx:03d}.parquet")

        ep_meta: dict[str, Any] = {
            "episode_index": ep_idx,
            "data/chunk_index": 0,
            "data/file_index": ep_idx,
            "dataset_from_index": global_idx,
            "dataset_to_index": global_idx + n,
            "task_name": ep["task_name"],
            "tasks": [instr],
            "length": n,
            "meta/episodes/chunk_index": 0,
            "meta/episodes/file_index": 0,
        }
        for vkey in VIDEO_KEYS:
            frames = ep["videos"][vkey]
            if video_hw is None:
                video_hw = (int(frames.shape[1]), int(frames.shape[2]))
            mp4_path = output_dir / f"videos/{vkey}/chunk-000/file-{ep_idx:03d}.mp4"
            encode_mp4_rgb(frames, mp4_path, fps=fps)
            ep_meta[f"videos/{vkey}/chunk_index"] = 0
            ep_meta[f"videos/{vkey}/file_index"] = ep_idx
            ep_meta[f"videos/{vkey}/from_timestamp"] = 0.0
            ep_meta[f"videos/{vkey}/to_timestamp"] = float(n) / float(fps)

        ep_rows.append(ep_meta)
        global_idx += n
        if (ep_idx + 1) % 25 == 0 or ep_idx + 1 == len(hdf5_files):
            print(f"[convert_lerobot] Converted {ep_idx + 1}/{len(hdf5_files)} episodes ({global_idx} frames)", flush=True)

    pq.write_table(pa.Table.from_pylist(ep_rows), output_dir / "meta/episodes/chunk-000/file-000.parquet")
    task_rows = [{"task_index": idx, "task": text} for text, idx in sorted(task_to_idx.items(), key=lambda kv: kv[1])]
    pq.write_table(pa.Table.from_pylist(task_rows), output_dir / "meta/tasks.parquet")

    h, w = video_hw or (240, 320)
    video_feature = {
        "dtype": "video",
        "shape": [h, w, 3],
        "names": ["height", "width", "channels"],
        "info": {
            "video.fps": float(fps),
            "video.height": h,
            "video.width": w,
            "video.channels": 3,
            "video.codec": "h264",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "has_audio": False,
        },
    }
    info = {
        "codebase_version": "v3.0",
        "robot_type": "aloha",
        "total_episodes": len(ep_rows),
        "total_frames": global_idx,
        "total_tasks": len(task_rows),
        "total_videos": len(ep_rows) * len(VIDEO_KEYS),
        "total_chunks": 1,
        "chunks_size": max(1000, len(ep_rows)),
        "fps": fps,
        "splits": {"train": f"0:{len(ep_rows)}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [14], "names": None},
            "action": {"dtype": "float32", "shape": [14], "names": None},
            "observation.state_ee": {"dtype": "float32", "shape": [16], "names": None},
            "action_ee": {"dtype": "float32", "shape": [16], "names": None},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
            VIDEO_KEYS[0]: video_feature,
            VIDEO_KEYS[1]: video_feature,
            VIDEO_KEYS[2]: video_feature,
        },
    }
    (output_dir / "meta/info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"[convert_lerobot] Wrote LeRobot v3.0 dataset to {output_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert RoboTwin / XPolicyLab HDF5 trajectories to LeRobot v3.0 (joint + EEF).")
    parser.add_argument("--input", nargs="+", required=True, type=Path, help="Input HDF5 file(s) or directory(ies).")
    parser.add_argument("--output", required=True, type=Path, help="Output LeRobot v3.0 dataset directory.")
    parser.add_argument("--max-episodes", type=int, default=None, help="Maximum episodes to convert per task.")
    parser.add_argument("--task-config", type=str, default=None, help="Only include HDF5 files under a matching subdirectory (e.g. demo_clean).")
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()
    convert_directory(
        args.input,
        args.output,
        max_episodes=args.max_episodes,
        fps=args.fps,
        task_config=args.task_config or None,
    )


if __name__ == "__main__":
    main()
