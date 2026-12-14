import numpy as np
import shutil
import argparse
import h5py
import dataclasses
from pathlib import Path
from typing import Any, Literal
import random
from tqdm import tqdm

import XPolicyLab.utils.process_data as _xpl_process_data
from XPolicyLab.utils.load_file import load_yaml
from XPolicyLab.utils.process_data import (
    decode_image_bit,
    get_robot_action_dim_info,
    pack_robot_state,
)

from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

# Same bench root get_robot_action_dim_info uses: parent of the XPolicyLab checkout.
BENCH_ROOT = Path(_xpl_process_data.__file__).resolve().parents[2]

CAMERA_ALIASES = {
    "cam_head": "cam_high",
    "cam_left_wrist": "cam_left_wrist",
    "cam_right_wrist": "cam_right_wrist",
}

@dataclasses.dataclass(frozen=True)
class DatasetConfig:
    use_videos: bool = False
    tolerance_s: float = 0.0001
    image_writer_processes: int = 0
    image_writer_threads: int = 1
    video_backend: str | None = None


DEFAULT_DATASET_CONFIG = DatasetConfig()

def create_empty_dataset(
    repo_id: str,
    robot_type: str,
    fps: int,
    mode: Literal["video", "image"] = "image",
    *,
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG,
    robot_action_dim_info: dict = None,
    action_type: str = "joint",
) -> LeRobotDataset:
    arm_dims = list(robot_action_dim_info["arm_dim"])
    ee_dims = list(robot_action_dim_info["ee_dim"])
    if action_type == "ee":
        # pack_robot_state stores a 7-value pose per arm for action_type='ee'.
        arm_dims = [7] * len(arm_dims)
    if len(arm_dims) == 1:
        prefixes = [""]
    elif len(arm_dims) == 2:
        prefixes = ["left_", "right_"]
    else:
        raise ValueError(f"Only single-arm or dual-arm robots are supported, got {len(arm_dims)} arms.")

    motors = []
    for prefix, arm_dim, ee_dim in zip(prefixes, arm_dims, ee_dims):
        arm_prefix = prefix if prefix else "arm_"
        ee_prefix = f"{prefix}ee_" if prefix else "ee_"
        motors.extend(f"{arm_prefix}{index}" for index in range(arm_dim))
        motors.extend(f"{ee_prefix}{index}" for index in range(ee_dim))
    MOTORS = motors

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(MOTORS),),
            "names": MOTORS,
        },
        "action": {
            "dtype": "float32",
            "shape": (len(MOTORS),),
            "names": [MOTORS],
        },
    }

    for camera_name in CAMERA_ALIASES.values():
        features[f"observation.images.{camera_name}"] = {
            "dtype": mode,
            "shape": (3, 480, 640),
            "names": ["height", "width", "channels"],
        }

    output_path = HF_LEROBOT_HOME / repo_id
    if output_path.exists():
        shutil.rmtree(output_path)

    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        robot_type=robot_type,
        features=features,
        use_videos=dataset_config.use_videos,
        tolerance_s=dataset_config.tolerance_s,
        image_writer_processes=dataset_config.image_writer_processes,
        image_writer_threads=dataset_config.image_writer_threads,
        video_backend=dataset_config.video_backend,
    )

def _load_compressed_images(group: h5py.Group, key: str) -> np.ndarray:
    return np.asarray(decode_image_bit(group[key]))

def _make_action_from_state(state: np.ndarray) -> np.ndarray:
    action = np.empty_like(state, dtype=np.float32)
    if len(state) == 1:
        action[0] = state[0]
        return action

    action[:-1] = state[1:]
    action[-1] = state[-1]
    return action

def _feature_array(value, expected_dim: int, name: str) -> np.ndarray:
    """Match the last axis to expected_dim from get_robot_action_dim_info.

    Gripper streams are sometimes stored as (T,) when ee_dim is 1. Other widths
    must already match the registry.
    """
    array = np.asarray(value)
    if array.shape[-1] == expected_dim:
        return array
    if expected_dim == 1 and array.ndim == 1:
        return array.reshape(-1, 1)
    raise ValueError(
        f"{name} last dim mismatch: expected {expected_dim}, got shape {array.shape}."
    )


def _dataset_state_dict(group, action_type: str, robot_action_dim_info: dict) -> dict[str, np.ndarray]:
    arm_dims = list(robot_action_dim_info["arm_dim"])
    ee_dims = list(robot_action_dim_info["ee_dim"])
    num_arms = len(arm_dims)
    if action_type == "ee":
        arm_dims = [7] * num_arms
    if num_arms == 1:
        arm_keys = ["joint_states"] if action_type == "joint" else ["ee_poses"]
        ee_keys = ["ee_joint_states"]
    elif num_arms == 2:
        arm_keys = (
            ["left_arm_joint_states", "right_arm_joint_states"]
            if action_type == "joint"
            else ["left_ee_poses", "right_ee_poses"]
        )
        ee_keys = ["left_ee_joint_states", "right_ee_joint_states"]
    else:
        raise ValueError(f"Only single-arm or dual-arm robots are supported, got {num_arms} arms.")

    state = {}
    for key, dim in zip(arm_keys, arm_dims):
        state[key] = _feature_array(group[key][:], dim, key)
    for key, dim in zip(ee_keys, ee_dims):
        state[key] = _feature_array(group[key][:], dim, key)
    return state


def load_data(ep_path, action_type: str, robot_action_dim_info: dict) -> dict[str, Any]:
    with h5py.File(ep_path, "r") as ep:
        state = pack_robot_state(
            {"state": _dataset_state_dict(ep["state"], action_type, robot_action_dim_info)},
            action_type,
            robot_action_dim_info,
            source_type="dataset",
        ).astype(np.float32)
        action = _make_action_from_state(state)

        images = {}
        for source_name, output_name in CAMERA_ALIASES.items():
            if source_name in ep["vision"]:
                images[output_name] = _load_compressed_images(ep["vision"][source_name], "colors")
        try:
            instructions = ep["instructions"]
        except KeyError:
            instructions = None

    return {
        "images": images,
        "state": state,
        "action": action,
        "velocity": None,
        "effort": None,
        "timestamps": None,
        "instructions": instructions,
    }

def main():
    parser = argparse.ArgumentParser(description="Process some episodes.")
    parser.add_argument("bench_name", type=str, help="Dataset bench name (e.g., RoboDojo)")
    parser.add_argument("ckpt_name", type=str, help="Run name; also selects raw task dir under data/<bench>/")
    parser.add_argument("env_cfg_type", type=str, help="Environment config type (e.g., arx_x5)")
    parser.add_argument("action_type", type=str, help="Action type for artifact naming (e.g., joint)")
    parser.add_argument(
        "expert_data_num",
        type=str,
        nargs="?",
        default=None,
        help="Optional number of episodes to process; non-numeric values are treated as raw_task_dirs.",
    )
    parser.add_argument(
        "raw_task_dirs",
        type=str,
        nargs="?",
        default=None,
        help="Optional raw task dir or comma-separated dirs under data/<bench>/; defaults to ckpt_name.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["video", "image"],
        default="image",
        help="Whether to store images as videos or individual image files",
    )
    parser.add_argument(
        "--instruction",
        type=str,
        default="Do your job.",
        help="Default instruction when not present in HDF5",
    )
    args = parser.parse_args()

    bench_name = args.bench_name
    ckpt_name = args.ckpt_name
    env_cfg_type = args.env_cfg_type
    action_type = args.action_type
    repo_id = f"{bench_name}-{ckpt_name}-{env_cfg_type}-{action_type}"
    mode = args.mode
    instruction = args.instruction
    expert_data_num = None
    raw_task_dirs_arg = args.raw_task_dirs
    if args.expert_data_num is not None:
        try:
            expert_data_num = int(args.expert_data_num)
        except ValueError:
            if args.raw_task_dirs is not None:
                raise ValueError("raw_task_dirs was provided twice.") from None
            raw_task_dirs_arg = args.expert_data_num
    raw_task_dirs = [item.strip() for item in (raw_task_dirs_arg or ckpt_name).split(",") if item.strip()]

    env_cfg = load_yaml(BENCH_ROOT / "env_cfg" / f"{env_cfg_type}.yml")
    robot_type = env_cfg["config"]["robot"]
    robot_action_dim_info = get_robot_action_dim_info(env_cfg_type)

    dataset = create_empty_dataset(
        repo_id=repo_id,
        robot_type=robot_type,
        fps=50, # pi default to 50
        mode=mode,
        dataset_config=DEFAULT_DATASET_CONFIG,
        robot_action_dim_info=robot_action_dim_info,
        action_type=action_type,
    )

    episode_files = []
    for raw_task_dir in raw_task_dirs:
        load_data_dir = BENCH_ROOT / "data" / str(bench_name) / raw_task_dir / str(env_cfg_type)
        task_episode_files = sorted(load_data_dir.glob("data/episode_*.hdf5"))
        if not task_episode_files:
            task_episode_files = sorted(load_data_dir.glob("*.hdf5"))
        episode_files.extend(task_episode_files)
    if expert_data_num is not None:
        episode_files = episode_files[:expert_data_num]
    for ep_file in tqdm(episode_files, desc="Processing episodes", unit="episode"):
        try:
            data = load_data(ep_file, action_type, robot_action_dim_info)
            num_frames = data["state"].shape[0]

            for i in range(num_frames):
                frame = {
                    "observation.state": data["state"][i],
                    "action": data["action"][i],
                    "task": instruction if data["instructions"] is None else random.choice(data["instructions"]),
                }
                for camera_name, images in data["images"].items():
                    frame[f"observation.images.{camera_name}"] = images[i]

                dataset.add_frame(frame)
            
            dataset.save_episode()
            dataset.hf_dataset = dataset.create_hf_dataset()
            tqdm.write(f"Finished {ep_file.name} with {num_frames} frames")
        except Exception as e:
            tqdm.write(f"Error processing episode {ep_file}: {e}")

if __name__ == "__main__":
    main()
