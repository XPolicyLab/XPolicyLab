"""XPolicyLab trajectories: delegate all stored image bits to the shared codec."""

import json

import numpy as np

from ..geometry import head_to_base, matrix_row, pose6d
from ..profiles import DIM, ROBOTWIN
from .common import Episode, single_segment


def camera_key(group, name):
    return "cam_head" if name == "cam_high" and name not in group else name


def _columns(group, embodiment):
    length = len(group[next(iter(group.keys() - {"mobile"}))])
    values = np.zeros((length, DIM), dtype=np.float32)
    valid = np.zeros_like(values, dtype=bool)
    for arm, j, e, g in (("left", 0, 7, 16), ("right", 17, 24, 33)):
        for suffix, start in (("arm_joint_states", j), ("ee_poses", e), ("ee_joint_states", g)):
            key = f"{arm}_{suffix}"
            if key not in group:
                continue
            array = np.asarray(group[key])[:length].reshape(length, -1)
            if suffix == "ee_poses":
                rows = np.isfinite(array).all(1) & (np.linalg.norm(array[:, 3:], axis=1) > 0)
                poses = np.full((length, 9), np.nan, dtype=np.float32)
                poses[rows] = pose6d(array[rows], tool_axes=embodiment == ROBOTWIN)
                array = poses
            width = {"arm_joint_states": 6, "ee_poses": 9, "ee_joint_states": 1}[suffix]
            if array.shape[1] != width:
                raise ValueError(f"{group.name}/{key}: expected width {width}")
            values[:, start:start + width] = array
            valid[:, start:start + width] = np.isfinite(array)
    return values, valid


def _instruction(file):
    key = "instruction" if "instruction" in file else "instructions"
    raw = file[key].asstr()[()]
    if isinstance(raw, np.ndarray):
        raw = raw.flat[0]
    if raw.lstrip().startswith("["):
        raw = json.loads(raw)[0]
    return raw


def open_episode(path, recipe, source):
    import h5py
    from XPolicyLab.utils.process_data import decode_image_bit

    embodiment = recipe["embodiment"]
    with h5py.File(path, "r") as file:
        state, state_valid = _columns(file["state"], embodiment)
        action, action_valid = (state, state_valid)
        if recipe.get("label_source", "state") == "action":
            action, action_valid = _columns(file["action"], embodiment)
        prompt = _instruction(file) if not source.get("instruction") else source["instruction"]
        camera = None
        if embodiment == ROBOTWIN:
            if not (state_valid[:, 7:16].all(1).any() and state_valid[:, 24:33].all(1).any()):
                raise ValueError(f"{path}: RoboTwin EEF SFT requires both observed arm poses")
            vision = file["vision"]
            camera = vision[camera_key(vision, "cam_high")]["extrinsic_matrix"][...]

    def frames(name, indices):
        with h5py.File(path, "r") as file:
            vision = file["vision"]
            dataset = vision[camera_key(vision, name)]["colors"]
            return np.stack([decode_image_bit(dataset[int(i)]) for i in indices])

    def camera_at(index):
        return None if camera is None else head_to_base(matrix_row(camera, index), "opencv_world_to_camera")

    return Episode(state, state_valid, action, action_valid, frames, lambda _: prompt, camera_at,
                   single_segment(prompt, min(len(state), len(action))))
