#!/usr/bin/env python3
"""Convert native xx recordings to xx-wam-mem's per-episode MP4/EE16 Parquet format.

Use the existing data_package environment (numpy/scipy/pandas/pyarrow/av), plus
ffmpeg on PATH. No simulator, CUDA, torch, or network access is needed.

    python scripts/robodojo/convert_xx_to_media.py --dry-run
    python scripts/robodojo/convert_xx_to_media.py --workers 4
    python scripts/robodojo/convert_xx_to_media.py --resume
    python scripts/robodojo/convert_xx_to_media.py --validate-only
    python scripts/robodojo/convert_xx_to_media.py --subset open-random --output data/robodojo_media_xx_open
    python scripts/robodojo/convert_xx_to_media.py --tasks fold_clothes fold_clothes_random --output data/selected_media

The open-random subset includes every open task and generalization task directories
ending in _random. Optional --tasks selects exact task names after --subset and
before --limit. All requested tasks must be present in the selected subset.
Filtering follows full source validation. Use the same --subset, --tasks,
--output and --limit for --resume or --validate-only; task order is immaterial.

Defaults are relative to this script. Inputs are ALWAYS read-only. The separately
authorized one-frame deletion is documented in robodojo_media_xx_cleanup.json;
this program never deletes, shifts, clips, or silently skips source episodes.
Dry-run validates metadata, numeric data, hashes and video headers. Conversion
also decodes every source/output frame and checks presentation timestamps.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import av
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parents[2] / "data"
BENCH = HERE.parent.parent
SOURCE = HERE / "data_xx"
OUTPUT = HERE / "robodojo_media_xx"
URDF = BENCH / "data/data_mirror/geometry/X5A.urdf"
URDF_SHA256 = "7aaa308a1a5b6a213d914db86ba09ddd6252f25cb498ac9a148bfa6c7166a423"
CLEANUP = HERE / "robodojo_media_xx_cleanup.json"
FORMAT = "xx_wam_mem-xx-media-v1"
SUBSET_RULES = {
    "all": ["*/*/*/_success_manifest.json"],
    "open-random": ["open/*/*/_success_manifest.json",
                    "generalization/*_random/*/_success_manifest.json"],
}
FPS = 25
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
JOINTS = [f"{side}_joint_{j}" for side in ("left", "right") for j in range(7)]
PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"
FIELDS = ["episode_index", "task_name", "dimension", "video_path", "parquet_path",
          "fps", "trim_start", "trim_end", "num_frames", "high_level_instruction", "training_prompt"]
PARQUET_SCHEMA = pa.schema([
    ("frame_index", pa.int64()), ("raw_frame_index", pa.int64()),
    ("action", pa.list_(pa.float32())), ("observation.state", pa.list_(pa.float32())),
    ("instruction", pa.string()),
])
KINEMATICS = dict(terminal_link="link6", position_unit="m", quaternion_order="wxyz",
                  state_base_yaw=1.5710982518, action_base_yaw=float(np.pi / 2),
                  left_base=[-.3, -.45, .765], right_base=[.3, -.45, .765],
                  quaternion_sign="ordered_rotation_product_without_canonicalization",
                  action_shift_applied=0, gripper="unchanged_normalized_control_target")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(encoded(value))
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory(source):
    return {p.relative_to(source).as_posix(): [p.stat().st_size, p.stat().st_mtime_ns]
            for p in sorted(source.rglob("*")) if p.is_file()}


def member(source, folder, name):
    require(isinstance(name, str) and name, f"Invalid source member: {name!r}")
    relative = Path(name)
    require(not relative.is_absolute() and ".." not in relative.parts,
            f"Expected relative input path: {name}")
    path = folder / relative
    require(path.resolve().is_relative_to(source.resolve()) and path.is_file(), f"Missing/unsafe input: {path}")
    return path


def load_chain():
    require(sha256(URDF) == URDF_SHA256, f"Geometry asset changed: {URDF}")
    root = ET.parse(URDF).getroot()
    chain = []
    for j in range(1, 7):
        node = root.find(f"joint[@name='joint{j}']")
        require(node is not None, f"Missing joint{j} in URDF")
        origin = node.find("origin")
        chain.append((np.fromstring(origin.get("xyz"), sep=" "),
                      Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")),
                      np.fromstring(node.find("axis").get("xyz"), sep=" ")))
    return chain


def joint_to_ee(values, field, chain):
    """Preserve the reference's quaternion signs, including negative scalar parts."""
    values = np.asarray(values, dtype=np.float64)
    require(values.ndim == 2 and values.shape[1] == 14 and np.isfinite(values).all(),
            "Expected finite Joint14 values")
    require(field in ("action", "observation.state"), f"Unknown field: {field}")
    yaw = KINEMATICS["action_base_yaw" if field == "action" else "state_base_yaw"]
    result = np.empty((len(values), 16), dtype=np.float32)
    for source, target, base in ((0, 0, KINEMATICS["left_base"]),
                                 (7, 8, KINEMATICS["right_base"])):
        rotation = Rotation.from_euler("z", np.full(len(values), yaw))
        position = np.broadcast_to(base, (len(values), 3)).copy()
        for j, (xyz, origin, axis) in enumerate(chain):
            position += rotation.apply(xyz)
            rotation = rotation * origin * Rotation.from_rotvec(values[:, source+j, None] * axis)
        result[:, target:target+3] = position
        # Rotation multiplication preserves the quaternion double cover. A matrix
        # round-trip or canonical=True changes supervised labels on some poses.
        result[:, target+3:target+7] = rotation.as_quat()[:, [3, 0, 1, 2]]
        result[:, target+7] = values[:, source+6]
    return result


def reference_check(chain):
    """315 paired frames covering 35 tasks, 105 episodes, and both arms/fields."""
    roots = [BENCH / "data" / name for name in
             ("RoboDojo_lerobot_v30_video", "RoboDojo_ee_lerobot_v30_video")]
    metadata = ds.dataset(roots[0] / "meta/episodes", format="parquet").to_table(
        columns=["episode_index", "length", "dataset_from_index"]).to_pylist()
    chosen = [e for e in metadata if e["episode_index"] % 100 in (0, 50, 99)]
    indices = [e["dataset_from_index"] + offset for e in chosen
               for offset in (0, e["length"] // 2, e["length"] - 1)]
    columns = ["index", "episode_index", "frame_index", "action", "observation.state"]
    tables = [ds.dataset(root / "data", format="parquet").to_table(
        columns=columns, filter=ds.field("index").isin(indices)).sort_by(
            [("index", "ascending")]).to_pydict() for root in roots]
    require(len(indices) == 315, "Official reference sample count changed")
    for key in columns[:3]:
        require(tables[0][key] == tables[1][key], f"Reference alignment differs: {key}")
    report = dict(frames=315, episodes=len(chosen), tasks=35, tolerance=1e-5, fields={})
    for field in columns[3:]:
        joints = np.asarray(tables[0][field], dtype=np.float32)
        expected = np.asarray(tables[1][field], dtype=np.float32)
        actual = joint_to_ee(joints, field, chain)
        error = np.abs(actual.astype(np.float64) - expected)
        require(error.max() <= 1e-5, f"Reference FK/sign mismatch: {field}: {error.max()}")
        require(np.array_equal(actual[:, [7, 15]], joints[:, [6, 13]]), "Gripper changed")
        report["fields"][field] = dict(max_component_error=float(error.max()),
                                       negative_w_components=int((expected[:, [3, 11]] < 0).sum()))
    return report


def video_check(path, length, width=640, height=480, *, deep=False):
    try:
        with av.open(str(path)) as container:
            require(len(container.streams.video) == 1 and not container.streams.audio,
                    f"Expected one video stream without audio: {path}")
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 1
            require((stream.width, stream.height, stream.average_rate) == (width, height, FPS),
                    f"Video size/rate mismatch: {path}")
            require(stream.codec_context.name == "h264" and
                    stream.codec_context.format.name == "yuv420p", f"Video codec mismatch: {path}")
            require(stream.frames in (0, length), f"Video header frame count mismatch: {path}")
            if deep:
                count = 0
                for i, frame in enumerate(container.decode(stream)):
                    require(frame.pts is not None and abs(float(frame.pts * frame.time_base) - i/FPS) <= 1e-6,
                            f"Non-contiguous video PTS at frame {i}: {path}")
                    require((frame.width, frame.height) == (width, height), f"Frame size changed: {path}")
                    count += 1
                require(count == length, f"Decoded {count} frames, expected {length}: {path}")
                return count
    except Exception as error:
        raise ValueError(f"Video validation failed: {path}: {error}") from error
    return length


def load_inputs(source, workers=4):
    before = inventory(source)
    episodes, referenced, expected_hashes = [], set(), {}
    manifests = sorted(source.glob("*/*/*/_success_manifest.json"))
    require(manifests, f"No success manifests: {source}")
    reference_stats = read_json(BENCH / "data/RoboDojo_lerobot_v30_video/meta/stats.json")
    for manifest in manifests:
        folder = manifest.parent
        data = read_json(manifest)
        require(data["task"] == folder.parent.name, f"Manifest task differs from directory: {manifest}")
        require(data["episode_count"] == len(data["episodes"]), f"Episode count differs: {manifest}")
        listed = {item["name"]: item for item in data["files"]}
        require(len(listed) == len(data["files"]), f"Duplicate inventory entry: {manifest}")
        for name, item in listed.items():
            path = member(source, folder, name)
            require(path.stat().st_size == item["size_bytes"], f"File size differs: {path}")
            expected_hashes[path] = item["sha256"]
        seen = set()
        for entry in data["episodes"]:
            traj = entry["trajectory"]
            label = f"{folder}: episode {entry['episode_index']}"
            require(entry["success"] is True and traj["status"] == "complete", f"Incomplete episode: {label}")
            require(entry["episode_index"] not in seen, f"Duplicate episode: {label}")
            seen.add(entry["episode_index"])
            schema = read_json(member(source, folder, traj["schema"]))
            contract = dict(schema_version=2, fps=25.0, vector_dtype="float32", vector_shape=[14],
                            joint_order=JOINTS, arm_unit="radian", arm_source="measured_joint_positions",
                            gripper_unit="normalized_control_target", gripper_clipped=False,
                            action_semantics="next_native_observation_action", action_shift_frames=1,
                            video_state_shift_frames=0)
            for key, value in contract.items():
                require(schema.get(key) == value, f"Unsupported schema {key}: {label}")
            for side in ("left", "right"):
                cal = schema["robot_calibration"][side]
                require(cal["gripper_scale"] == [-.01, .044] and cal["gripper_sign"] == 1,
                        f"Gripper calibration differs: {label}")
            require(traj["fps"] == FPS and traj["schema_version"] == 2 and
                    traj["action_semantics"] == contract["action_semantics"], f"Trajectory schema differs: {label}")
            require(set(traj["videos"]) == set(CAMERAS), f"Camera list differs: {label}")
            path = member(source, folder, traj["csv"])
            videos = [member(source, folder, traj["videos"][cam]) for cam in CAMERAS]
            for item in (path, *videos):
                relative = item.relative_to(source).as_posix()
                require(item in expected_hashes and relative not in referenced, f"Missing/reused file: {item}")
                referenced.add(relative)
            frame = pd.read_csv(path, float_precision="round_trip", keep_default_na=False)
            require(list(frame.columns) == schema["columns"], f"CSV columns differ: {path}")
            n = len(frame)
            require(n > 1, f"Single-frame/empty trajectory requires explicit review: {path}")
            require(traj["rows"] == traj["valid_actions"] == n and traj["invalid_intervals"] == 0
                    and traj["captured_frames"] == n + 1, f"Trajectory row counts differ: {path}")
            for key, value in dict(episode_index=entry["episode_index"], seed=data["seed"],
                                   layout_id=entry["layout_id"], task_name=data["task"]).items():
                require(frame[key].eq(value).all(), f"CSV {key} differs: {path}")
            instructions = frame.instruction.unique()
            require(len(instructions) == 1 and isinstance(instructions[0], str) and instructions[0].strip(),
                    f"Missing/changing instruction: {path}")
            require(np.array_equal(frame.frame_index, np.arange(n)), f"Frame indices differ: {path}")
            for key in ("timestamp", "sim_timestamp"):
                times = frame[key].to_numpy(dtype=np.float64)
                require(np.isfinite(times).all() and np.allclose(times-times[0], np.arange(n)/FPS,
                        atol=1e-6, rtol=0), f"Time intervals differ: {path}/{key}")
                if key == "timestamp":
                    require(abs(times[0]) <= 1e-6, f"Video timestamp does not start at zero: {path}")
            require(frame.action_valid.eq(1).all() and np.array_equal(frame.terminal,
                    np.r_[np.zeros(n-1, dtype=int), 1]), f"Action/terminal flags differ: {path}")
            arrays, warnings = {}, []
            for key in ("action", "observation.state"):
                values = frame[[f"{key}.{j}" for j in JOINTS]].to_numpy(dtype=np.float64)
                values32 = values.astype(np.float32)
                require(np.isfinite(values32).all() and np.array_equal(values, values32.astype(np.float64)),
                        f"Expected finite float32 {key}: {path}")
                require(((values32[:, [6, 13]] >= -1e-6) & (values32[:, [6, 13]] <= 1+1e-6)).all(),
                        f"Invalid normalized gripper values: {path}")
                arrays[key] = values32
                outside = ((values < np.asarray(reference_stats[key]["min"])-1e-6) |
                           (values > np.asarray(reference_stats[key]["max"])+1e-6))
                if outside.any():
                    warnings.append(dict(field=key, outside_reference_count=outside.sum(axis=0).tolist()))
            require(np.array_equal(arrays["action"][:-1], arrays["observation.state"][1:]),
                    f"Existing action alignment differs: {path}")
            prior_length = None
            for trim in traj.get("trim_history", []):
                start, end, total = trim["start_frame"], trim["end_frame"], trim["source_frames"]
                require(0 <= start <= end < total and (prior_length is None or total == prior_length),
                        f"Invalid trim history: {path}")
                prior_length = end-start+1
            require(prior_length is None or prior_length == n, f"Trim history length differs: {path}")
            episodes.append(dict(csv=path, videos=videos, length=n, arrays=arrays,
                                 dimension=folder.parent.parent.name, task=data["task"], seed=int(data["seed"]),
                                 original_index=int(entry["episode_index"]), instruction=instructions[0],
                                 manifest=manifest, entry=entry, source_info=data.get("source", {}),
                                 source_episode=data.get("episode_sources", {}).get(str(entry["episode_index"])),
                                 warnings=warnings))
    actual = {p for p in before if Path(p).suffix.lower() in (".mp4", ".csv")}
    require(actual == referenced, f"Unreferenced or missing CSV/MP4: {sorted(actual ^ referenced)[:10]}")
    require(episodes, "No episodes to convert")
    episodes.sort(key=lambda e: (e["dimension"], e["task"], e["seed"], e["original_index"]))
    video_lengths = {v: e["length"] for e in episodes for v in e["videos"]}

    def verify(path):
        digest = sha256(path)
        if path in expected_hashes:
            require(digest == expected_hashes[path], f"Source SHA-256 differs: {path}")
        if path in video_lengths:
            video_check(path, video_lengths[path])
        return path.relative_to(source).as_posix(), digest

    hashes = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (relative, digest) in enumerate(pool.map(verify, [source/p for p in before]), 1):
            hashes[relative] = digest
            if i % 1000 == 0:
                log(f"Verified input hashes/headers {i}/{len(before)}")
    require(inventory(source) == before, "Source changed during preflight")
    return episodes, before, hashes


def cleanup_record(source):
    if source.resolve() != SOURCE.resolve():
        return dict(status="not_applicable", source=str(source), removed_files=[])
    record = read_json(CLEANUP)
    require(record["status"] == "complete" and Path(record["source"]).resolve() == source.resolve(),
            "Incomplete source cleanup")
    require(sha256(source/record["manifest"]) == record["manifest_sha256_after"], "Cleanup manifest changed")
    require(all(not (source/r["path"]).exists() for r in record["removed_files"]), "Deleted source files reappeared")
    return dict(record, source=str(source))


def metadata_row(episode, index):
    stem = f"episode_{index:06d}"
    return dict(episode_index=index, task_name=episode["task"], dimension=episode["dimension"],
                video_path=f"videos_original/{stem}.mp4", parquet_path=f"data/{stem}.parquet",
                fps=FPS, trim_start=0, trim_end=episode["length"], num_frames=episode["length"],
                high_level_instruction=episode["instruction"], training_prompt=PROMPT.format(task=episode["instruction"]))


def make_table(episode, chain):
    n = episode["length"]
    values = {key: joint_to_ee(episode["arrays"][key], key, chain).tolist()
              for key in ("action", "observation.state")}
    return pa.Table.from_pydict(dict(frame_index=np.arange(n), raw_frame_index=np.arange(n),
                                   **values, instruction=[episode["instruction"]]*n), schema=PARQUET_SCHEMA)


def render(episode, output):
    temporary = output.with_suffix(".partial.mp4")
    temporary.unlink(missing_ok=True)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-n", "-filter_complex_threads", "1"]
    filters = []
    for i, path in enumerate(episode["videos"]):
        cmd += ["-threads", "1", "-i", str(path)]
        scale = "scale=640:480" if i == 0 else "crop=w='min(iw,ih*4/3)':h='min(ih,iw*3/4)',scale=240:240"
        filters.append(f"[{i}:v]{scale},setsar=1,setpts=N/(25*TB)[v{i}]")
    filters += ["[v1][v2]vstack=inputs=2[side]", "[v0][side]hstack=inputs=2[v]"]
    cmd += ["-filter_complex", ";".join(filters), "-map", "[v]", "-an", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-threads", "1", str(temporary)]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        require(result.returncode == 0, f"ffmpeg failed for {episode['csv']}: {result.stderr}")
        video_check(temporary, episode["length"], 880, 480, deep=True)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def verify_episode(root, episode, index, chain, record, *, deep=True):
    row = metadata_row(episode, index)
    require(record["episode_index"] == index and record["frames"] == episode["length"], "Completion record differs")
    for key in ("video_path", "parquet_path"):
        path = root / row[key]
        require(path.is_file() and sha256(path) == record["sha256"][row[key]], f"Output SHA-256 differs: {path}")
    table = pq.read_table(root/row["parquet_path"])
    require(table.schema.equals(PARQUET_SCHEMA, check_metadata=False) and table.equals(make_table(episode, chain)),
            f"Parquet values/schema differ: {row['parquet_path']}")
    if deep:
        video_check(root/row["video_path"], episode["length"], 880, 480, deep=True)
    return record


def convert_episode(stage, episode, index, chain):
    row = metadata_row(episode, index)
    completed = stage / f".conversion/episodes/{index:06d}.json"
    if completed.exists():
        return verify_episode(stage, episode, index, chain, read_json(completed))
    for video in episode["videos"]:
        video_check(video, episode["length"], deep=True)
    parquet = stage / row["parquet_path"]
    temporary = parquet.with_suffix(".partial.parquet")
    table = make_table(episode, chain)
    pq.write_table(table, temporary, compression="zstd")
    require(pq.read_table(temporary).equals(table), f"Parquet readback differs: {temporary}")
    temporary.replace(parquet)
    render(episode, stage/row["video_path"])
    record = dict(episode_index=index, frames=episode["length"], source_cameras_decoded=3,
                  output_decoded=True, sha256={row[k]: sha256(stage/row[k]) for k in ("video_path", "parquet_path")})
    atomic_json(completed, record)
    return record


def source_row(episode, index, source, hashes):
    paths = [episode["csv"], *episode["videos"]]
    return dict(episode_index=index, source_dataset="xx", source_manifest=episode["manifest"].relative_to(source).as_posix(),
                source_csv=episode["csv"].relative_to(source).as_posix(), seed=episode["seed"],
                original_episode_index=episode["original_index"], original_episode=episode["entry"],
                source_info=episode["source_info"], source_episode=episode["source_episode"],
                source_hashes={p.relative_to(source).as_posix(): hashes[p.relative_to(source).as_posix()] for p in paths},
                warnings=episode["warnings"])


def summary_counts(episodes):
    return dict(episodes=len(episodes), frames=sum(e["length"] for e in episodes),
                tasks=len({e["task"] for e in episodes}), prompts=len({e["instruction"] for e in episodes}),
                skipped=0, episodes_outside_joint_reference_range=sum(bool(e["warnings"]) for e in episodes))


def normalize_tasks(tasks):
    if tasks is None:
        return None
    require(isinstance(tasks, (list, tuple)) and len(tasks) > 0 and
            all(isinstance(task, str) and task and task == task.strip() for task in tasks),
            "tasks must be a nonempty list of exact task names")
    return sorted(set(tasks))


def select_episodes(episodes, source, subset, tasks=None):
    """Select by source directories, preserving the validated episode order."""
    require(subset in SUBSET_RULES, f"Unknown subset: {subset}")
    tasks = normalize_tasks(tasks)
    selected = []
    for episode in episodes:
        dimension, task, _, _ = episode["manifest"].relative_to(source).parts
        if subset == "all" or dimension == "open" or (dimension == "generalization" and task.endswith("_random")):
            selected.append(episode)
    require(selected, f"No episodes selected for subset: {subset}")
    if tasks is not None:
        missing = sorted(set(tasks) - {episode["task"] for episode in selected})
        require(not missing, f"Requested tasks absent from subset {subset!r}: {missing}")
        selected = [episode for episode in selected if episode["task"] in tasks]
    return selected


def validate_publication(root, episodes, source, hashes, chain, identity, *, deep=True, workers=4):
    require(read_json(root/".conversion/identity.json") == identity, "Published conversion identity differs")
    summary = read_json(root/"conversion.json")
    for key, value in summary_counts(episodes).items():
        require(summary[key] == value, f"Published summary differs: {key}")
    for key, value in identity["selection"].items():
        require(summary[key] == value, f"Published selection differs: {key}")
    for name, digest in summary["metadata_sha256"].items():
        require(sha256(root/name) == digest, f"Published metadata hash differs: {name}")
    with (root/"full_episode_metadata.csv").open(newline="") as handle:
        reader = csv.DictReader(handle)
        actual = list(reader)
        require(reader.fieldnames == FIELDS and actual == [
            {k: str(v) for k, v in metadata_row(e, i).items()} for i, e in enumerate(episodes)],
            "Published metadata rows differ")
    provenance = [json.loads(line) for line in (root/"episode_sources.jsonl").read_text().splitlines()]
    require(provenance == [source_row(e, i, source, hashes) for i, e in enumerate(episodes)], "Provenance differs")
    for folder, key in (("data", "parquet_path"), ("videos_original", "video_path")):
        require({p.relative_to(root).as_posix() for p in (root/folder).iterdir()} ==
                {metadata_row(e, i)[key] for i, e in enumerate(episodes)}, f"Unexpected files: {root/folder}")
    if deep:
        def check(item):
            i, e = item
            return verify_episode(root, e, i, chain, read_json(root/f".conversion/episodes/{i:06d}.json"))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, _ in enumerate(pool.map(check, enumerate(episodes)), 1):
                if i % 100 == 0 or i == len(episodes):
                    log(f"Validated published episodes {i}/{len(episodes)}")
    return summary


def convert(source=SOURCE, output=OUTPUT, *, workers=4, limit=None, dry_run=False,
            resume=False, validate_only=False, check_reference=True, subset="all", tasks=None):
    require(subset in SUBSET_RULES, f"Unknown subset: {subset}")
    tasks = normalize_tasks(tasks)
    require(workers >= 1 and (limit is None or limit >= 1), "workers and limit must be positive")
    require(not (dry_run and (resume or validate_only)), "dry-run cannot resume/validate outputs")
    require(not Path(output).is_symlink(), "Output directory must not be a symlink")
    # Keep the logical input spelling in provenance; resolve only for safety/I/O checks.
    source, output = Path(os.path.abspath(source)), Path(output).resolve()
    physical_source = source.resolve()
    require(source.is_dir() and not output.is_relative_to(physical_source) and not physical_source.is_relative_to(output),
            "Input/output paths must be separate")
    require(shutil.which("ffmpeg"), "ffmpeg is required")
    chain = load_chain()
    reference = reference_check(chain) if check_reference else {"test_fixture": True}
    cleanup = cleanup_record(source)
    episodes, snapshot, hashes = load_inputs(source, workers)
    input_count = len(episodes)
    episodes = select_episodes(episodes, source, subset, tasks)
    selected_count = len(episodes)
    if limit is not None:
        episodes = episodes[:limit]
    selection = dict(subset=subset, selection_rules=SUBSET_RULES[subset], input_episodes=input_count,
                     selected_episodes=selected_count, excluded_episodes=input_count-selected_count,
                     limit_excluded_episodes=selected_count-len(episodes),
                     complete_selection=len(episodes) == selected_count,
                     complete_source=len(episodes) == input_count)
    if tasks is not None:
        selection["task_filter"] = tasks
    counts = summary_counts(episodes)
    log(f"Preflight passed: {counts}; selection={selection}")
    if dry_run:
        return dict(counts, **selection, dry_run=True, reference_validation=reference)
    identity = dict(format=FORMAT, source=str(source), output=str(output),
                    script_sha256=sha256(Path(__file__)), urdf_sha256=URDF_SHA256,
                    source_fingerprint=hashlib.sha256(encoded(dict(snapshot=snapshot, hashes=hashes))).hexdigest(),
                    cleanup_sha256=hashlib.sha256(encoded(cleanup)).hexdigest(),
                    kinematics=KINEMATICS, limit=limit, episodes=len(episodes), reference_validation=reference,
                    selection=selection,
                    encoding=dict(codec="libx264", crf=20, preset="veryfast", pixel_format="yuv420p"))
    if validate_only:
        result = validate_publication(output, episodes, source, hashes, chain, identity, workers=workers)
        require(inventory(source) == snapshot, "Source changed during validation")
        return result
    stage = output.with_name("." + output.name + ".partial")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_name("." + output.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists() and any(output.iterdir()):
            require(resume, f"Output is not empty; use a fresh output or --resume: {output}")
            result = validate_publication(output, episodes, source, hashes, chain, identity, workers=workers)
            require(inventory(source) == snapshot, "Source changed during validation")
            return result
        if stage.exists():
            require(resume and not stage.is_symlink(), f"Staging exists; use --resume: {stage}")
            require(read_json(stage/".conversion/identity.json") == identity,
                    "Cannot resume: source, script, geometry, options, or reference validation changed")
        else:
            require(not resume, f"No staging/output to resume: {output}")
            stage.mkdir()
            for folder in ("data", "videos_original", ".conversion/episodes"):
                (stage/folder).mkdir(parents=True)
            atomic_json(stage/".conversion/identity.json", identity)
        start = time.monotonic()
        log(f"Converting {len(episodes)} episodes with {workers} workers into {stage}")
        pool = ThreadPoolExecutor(max_workers=workers)
        futures = [pool.submit(convert_episode, stage, e, i, chain) for i, e in enumerate(episodes)]
        try:
            for completed, future in enumerate(as_completed(futures), 1):
                future.result()
                if completed % 25 == 0 or completed == len(episodes):
                    log(f"Converted/verified {completed}/{len(episodes)}; elapsed {time.monotonic()-start:.1f}s")
        except BaseException:
            for future in futures:
                future.cancel()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        require(inventory(source) == snapshot, "Source changed during conversion; output not published")
        rows = [metadata_row(e, i) for i, e in enumerate(episodes)]
        with (stage/"full_episode_metadata.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        with (stage/"episode_sources.jsonl").open("w", encoding="utf-8") as handle:
            for i, episode in enumerate(episodes):
                handle.write(json.dumps(source_row(episode, i, source, hashes), ensure_ascii=False, allow_nan=False)+"\n")
        atomic_json(stage/"source_cleanup.json", cleanup)
        summary = dict(counts, **selection, format=FORMAT, source=str(source), output=str(output), fps=FPS,
                       video_size=[480, 880], kinematics=KINEMATICS, urdf_sha256=URDF_SHA256,
                       reference_validation=reference, source_fingerprint=identity["source_fingerprint"],
                       deleted_episodes=1 if cleanup["status"] == "complete" else 0,
                       validation=dict(source_video_frames_decoded=counts["frames"]*3,
                                       output_video_frames_decoded=counts["frames"], parquet_readback=True,
                                       contiguous_25hz_pts=True, source_sha256_verified=True),
                       elapsed_seconds=time.monotonic()-start,
                       metadata_sha256={name: sha256(stage/name) for name in
                           ("full_episode_metadata.csv", "episode_sources.jsonl", "source_cleanup.json")})
        atomic_json(stage/"conversion.json", summary)
        validate_publication(stage, episodes, source, hashes, chain, identity, deep=False)
        require(inventory(source) == snapshot, "Source changed before publication")
        if output.exists():
            require(not output.is_symlink() and not any(output.iterdir()), "Output became nonempty before publication")
            output.rmdir()
        stage.rename(output)
        log(f"Published {output}")
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--subset", choices=SUBSET_RULES, default="all",
                        help="Source subset (default: all); filtered before --limit")
    parser.add_argument("--tasks", nargs="+", metavar="TASK_NAME",
                        help="Exact task names to include after --subset and before --limit")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    try:
        result = convert(**vars(args))
    except Exception as error:
        parser.exit(1, f"Conversion failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
