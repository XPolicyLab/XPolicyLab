import json
from fractions import Fraction

import numpy as np
import pytest

from motubrain_sft.geometry import TOOL, rotation6d
from motubrain_sft.profiles import ASTRI_JOINT
from motubrain_sft.readers import lerobot, mbdf, robotwin_hdf5, xpolicylab_hdf5


def write_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content))


def test_mbdf_canonical_and_body_to_optical(tmp_path):
    torch = pytest.importorskip("torch")
    state = torch.zeros(3, 55)
    mask = torch.zeros(3, 55, dtype=bool)
    state[:, 7:16] = torch.tensor([1, 2, 3, *rotation6d(TOOL)])
    mask[:, 7:16] = True
    torch.save({"__canonical55__": state, "__canonical55_mask__": mask}, tmp_path / "state.pt")
    body_pose = np.eye(4)
    body_pose[:3, 3] = [1, 2, 3]
    optical = np.eye(4)
    optical[:3, :3] = TOOL.T
    torch.save({"cam_high": {"extrinsic": torch.tensor(body_pose).repeat(3, 1, 1)}}, tmp_path / "camera.pt")
    write_json(tmp_path / "meta.json", {
        "resolved_config": {"camera_calibration": {"optical_from_body": optical.tolist()}},
        "coarse_en": [dict(start_frame=0, end_frame=2, instruction="coarse")],
        "fine_en": [dict(start_frame=1, end_frame=1, instruction="fine")],
    })
    record = mbdf.open_episode(tmp_path, {}, {"caption_levels": ["fine_en", "coarse_en"]})
    np.testing.assert_array_equal(record.state, state)
    np.testing.assert_array_equal(record.action_valid, mask)
    np.testing.assert_allclose(record.camera(1), body_pose @ np.linalg.inv(optical))
    assert record.caption(0) == "coarse" and record.caption(1) == "fine"
    assert [(s["start"], s["end"]) for s in record.segments] == [(0, 0), (1, 1), (2, 2)]


@pytest.mark.parametrize("version", ["2.1", "3.0"])
def test_lerobot_episode_offsets_and_25d_columns(version, tmp_path, monkeypatch):
    pa, pq = pytest.importorskip("pyarrow"), pytest.importorskip("pyarrow.parquet")
    v3 = version == "3.0"
    root = tmp_path
    key = "observation.images.cam_high"
    data_path = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet" if v3 else (
        "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    )
    video_path = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4" if v3 else (
        "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    )
    write_json(root / "meta/info.json", dict(codebase_version="v" + version, fps=30,
               data_path=data_path, video_path=video_path, features={key: dict(dtype="video")}))
    row = dict(episode_index=0, length=2)
    if v3:
        row.update({"data/chunk_index": 0, "data/file_index": 2,
                    f"videos/{key}/chunk_index": 7, f"videos/{key}/file_index": 3,
                    f"videos/{key}/from_timestamp": 1.0})
        meta_path = root / "meta/episodes/chunk-000/file-000.parquet"
        meta_path.parent.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist([row]), meta_path)
        pq.write_table(pa.table({"task_index": [0], "task": ["Pick"]}), root / "meta/tasks.parquet")
    else:
        (root / "meta/episodes.jsonl").write_text(json.dumps(row) + "\n")
        (root / "meta/tasks.jsonl").write_text('{"task_index":0,"task":"Pick"}\n')
    data = root / data_path.format(chunk_index=0, episode_chunk=0, episode_index=0, file_index=2)
    data.parent.mkdir(parents=True)
    joints = [list(range(25)), list(range(25, 50))]
    commands = [[value + 50 for value in row] for row in joints]
    pq.write_table(pa.table({"frame_index": [0, 1], "episode_index": [0, 0], "task_index": [0, 0],
                            "observation.state": joints, "action": commands}), data)

    def frames(path, indices, *, fps, offset):
        assert path == root / video_path.format(
            video_key=key, chunk_index=7, file_index=3, episode_chunk=0, episode_index=0
        )
        assert indices == [0, 1] and fps == 30 and offset == (1.0 if v3 else 0.0)
        return np.empty((2, 2, 2, 3), np.uint8)

    monkeypatch.setattr(lerobot, "video_frames", frames)
    record = lerobot.open_episode(root, {"embodiment": "astribot_s1"}, {}, 0)
    np.testing.assert_array_equal(record.action[:, ASTRI_JOINT], joints)
    assert record.action_valid.sum() == 50
    assert record.caption(1) == "Pick"
    assert record.segments == (dict(start=0, end=1, instruction="Pick"),)
    assert record.read_frames("cam_high", [0, 1]).shape == (2, 2, 2, 3)
    command = lerobot.open_episode(root, {"embodiment": "astribot_s1", "label_source": "action"}, {}, 0)
    np.testing.assert_array_equal(command.action[:, ASTRI_JOINT], commands)


def test_xpolicylab_shared_codec_and_robo32(tmp_path):
    h5py = pytest.importorskip("h5py")
    codec = pytest.importorskip("XPolicyLab.utils.process_data")
    pose = np.array([[1., 2., 3., 1., 0., 0., 0.]] * 2)
    rgb = np.zeros((16, 16, 3), np.uint8)
    rgb[..., 0] = 240
    jpeg = codec.encode_image_bit(rgb)
    path = tmp_path / "episode.hdf5"
    with h5py.File(path, "w") as file:
        file["instruction"] = "Pick"
        for arm in ("left", "right"):
            file[f"state/{arm}_arm_joint_states"] = np.ones((2, 6))
            file[f"state/{arm}_ee_joint_states"] = np.ones((2, 1))
            file[f"state/{arm}_ee_poses"] = pose
            file[f"action/{arm}_arm_joint_states"] = np.full((2, 6), 3.0)
        file["vision/cam_head/colors"] = np.stack((jpeg, jpeg))
    record = xpolicylab_hdf5.open_episode(path, {"embodiment": "arx_x5"}, {})
    assert record.action_valid[0].sum() == 32
    np.testing.assert_array_equal(record.read_frames("cam_high", [1])[0], codec.decode_image_bit(jpeg))
    np.testing.assert_allclose(record.action[0, 10:16], rotation6d(np.eye(3)))
    command = xpolicylab_hdf5.open_episode(path, {"embodiment": "arx_x5", "label_source": "action"}, {})
    assert (command.action[:, :6] == 3).all()
    assert not command.action_valid[:, 7:16].any()


def test_native_robotwin_wxyz_and_gl_transform(tmp_path):
    h5py = pytest.importorskip("h5py")
    av = pytest.importorskip("av")
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    rgb[..., 0] = 240
    encoder = av.CodecContext.create("mjpeg", "w")
    encoder.width = encoder.height = 16
    encoder.pix_fmt = "yuvj420p"
    encoder.time_base = Fraction(1, 30)
    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
    packets = encoder.encode(frame.reformat(format=encoder.pix_fmt)) + encoder.encode(None)
    jpeg = np.array(list(bytes(packets[0])), dtype=np.uint8)
    pose = np.array([[1., 2., 3., 1., 0., 0., 0.]] * 2)
    gl = np.eye(4)
    gl[:3, 3] = [2, 3, 4]
    path = tmp_path / "episode.hdf5"
    with h5py.File(path, "w") as file:
        for arm in ("left", "right"):
            file[f"endpose/{arm}_endpose"] = pose
            file[f"joint_action/{arm}_gripper"] = [0.1, 0.9]
        file["observation/head_camera/cam2world_gl"] = np.stack((gl, gl))
        file["observation/head_camera/rgb"] = np.stack((jpeg, jpeg))
    record = robotwin_hdf5.open_episode(path, {}, {"instruction": "Pick"})
    assert record.action_valid[0].sum() == 20
    assert record.caption(0) == "Pick"
    np.testing.assert_allclose(record.action[1, 10:16], rotation6d(TOOL))
    np.testing.assert_allclose(record.camera(1), gl @ np.diag([1, -1, -1, 1]))
    decoded = record.read_frames("cam_high", [1])[0]
    assert decoded[..., 0].mean() > 220 and decoded[..., 2].mean() < 20
    np.testing.assert_allclose(record.action[:, 16], [0.1, 0.9])


def test_native_robotwin_vector_gripper_takes_precedence(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "episode.hdf5"
    vector = np.zeros((2, 14))
    vector[:, 6], vector[:, 13] = [0.2, 0.3], [0.7, 0.8]
    with h5py.File(path, "w") as file:
        file["joint_action/vector"] = vector
        for arm in ("left", "right"):
            file[f"endpose/{arm}_endpose"] = np.array([[1, 2, 3, 1, 0, 0, 0]] * 2)
            file[f"endpose/{arm}_gripper"] = [9, 9]
        file["observation/head_camera/cam2world_gl"] = np.eye(4)
    record = robotwin_hdf5.open_episode(path, {}, {"instruction": "Pick"})
    np.testing.assert_allclose(record.action[:, [16, 33]], vector[:, [6, 13]])
