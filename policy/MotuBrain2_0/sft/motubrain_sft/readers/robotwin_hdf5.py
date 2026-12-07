"""Read native RoboTwin episodes without interpreting native JPEGs as legacy bits."""

from io import BytesIO
from pathlib import Path

import numpy as np

from ..geometry import head_to_base, matrix_row, pose6d
from ..profiles import DIM
from .common import Episode, read_json, single_segment


CAMERA_KEYS = dict(cam_high="head_camera", cam_left_wrist="left_camera", cam_right_wrist="right_camera")


def _rgb(value):
    if isinstance(value, np.ndarray) and value.ndim == 3 and value.shape[-1] == 3:
        return value
    import av

    with av.open(BytesIO(bytes(value)), format="mjpeg") as container:
        return next(container.decode(video=0)).to_ndarray(format="rgb24")


def open_episode(path, recipe, source):
    import h5py

    path = Path(path)
    with h5py.File(path, "r") as file:
        endpose = file["endpose"]
        joints = file["joint_action"]
        vector = joints.get("vector")
        length = len(endpose["left_endpose"])
        actions = np.zeros((length, DIM), dtype=np.float32)
        mask = np.zeros_like(actions, dtype=bool)
        for arm, start, grip_index in (("left", 7, 6), ("right", 24, 13)):
            actions[:, start:start+9] = pose6d(endpose[f"{arm}_endpose"][...], tool_axes=True)
            grip = f"{arm}_gripper"
            group = endpose if grip in endpose else joints
            actions[:, start+9] = vector[:, grip_index] if vector is not None else group[grip][...].reshape(-1)
            mask[:, start:start+10] = np.isfinite(actions[:, start:start+10])
        camera = file["observation/head_camera/cam2world_gl"][...]
        instruction = source.get("instruction")
        if not instruction and "instruction" in file:
            instruction = file["instruction"].asstr()[()]
    if not instruction:
        sidecar = path.parent.parent / "instructions" / path.with_suffix(".json").name
        captions = read_json(sidecar)
        instruction = captions["seen"][0]

    def frames(name, indices):
        with h5py.File(path, "r") as file:
            rgb = file[f"observation/{CAMERA_KEYS[name]}/rgb"]
            return np.stack([_rgb(rgb[int(i)]) for i in indices])

    def camera_at(index):
        return head_to_base(matrix_row(camera, index), "gl_camera_to_world")

    return Episode(actions, mask, actions, mask, frames, lambda _: instruction, camera_at,
                   single_segment(instruction, length))
