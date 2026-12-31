"""Small deterministic reader, alignment and label fixtures (no torch required)."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from motubrain_sft.data import Windows
from motubrain_sft.cli import prepare
from motubrain_sft.files import sha256
from motubrain_sft.geometry import TOOL, head_to_base, pose6d, rotation6d
from motubrain_sft.normalization import fit, import_stats, stats_arrays
from motubrain_sft.profiles import (
    ARX_JOINT, ASTRI_JOINT, active_mask, action_targets, export_profile, packed_joints,
    preset_profile, render_prompt,
)
from motubrain_sft.readers.common import Episode, instruction_at
from motubrain_sft.window import critical_density, offsets


def recipe(embodiment, name="", frames=13, stride=6, frequency=2):
    return dict(embodiment=embodiment, profile_name=name, num_frames=frames,
                video_downsample_rate=stride, video_action_freq=frequency,
                prompt_template="{instruction}")


class TestData(unittest.TestCase):
    def test_native_row_alignment(self):
        arx = recipe("arx_x5", frames=9, stride=4, frequency=4)
        video, action = offsets(arx)
        np.testing.assert_array_equal(video + 11, np.arange(11, 44, 4))
        np.testing.assert_array_equal(action + 11, np.arange(12, 44))
        twin = recipe("aloha_agilex")
        video, action = offsets(twin)
        np.testing.assert_array_equal(video, np.arange(0, 73, 6))
        np.testing.assert_array_equal(action, np.arange(3, 73, 3))
        dense = {**twin, "video_downsample_rate": 2, "action_index_mode": "dense"}
        np.testing.assert_array_equal(offsets(dense)[1], np.arange(1, 25))

    def test_window_index_does_not_cross_episode_boundaries(self):
        config = recipe("arx_x5", frames=9, stride=4, frequency=4)
        lengths = [31, 33, 38, 30, 35]
        records = [dict(path=str(i), length=length) for i, length in enumerate(lengths)]
        manifest = dict(format="xpolicylab-hdf5", episodes=records, anchor_stride=2, options={})
        windows = Windows(manifest, config, preset_profile(config))
        self.assertEqual([windows.locate(i) for i in range(len(windows))],
                         [(0, 0), (0, 2), (1, 0), (2, 0), (2, 2), (2, 4), (3, 0), (4, 0), (4, 2)])

    def test_caption_boundaries_and_short_segment_clamping(self):
        config = recipe("arx_x5", frames=9, stride=4, frequency=4)
        profile = preset_profile(config)
        profile["views"] = [{"name": "head"}]
        records = [dict(path="episode", length=50, segments=[
            dict(start=0, end=4, instruction="first"),
            dict(start=5, end=43, instruction="second"),
            dict(start=44, end=46, instruction="too short"),
            dict(start=47, end=49, instruction="also too short"),
        ])]
        windows = Windows(dict(format="mbdf", episodes=records, anchor_stride=2, options={}), config, profile)
        windows.open_episode = lambda number: SimpleNamespace(
            read_frames=lambda name, rows: np.array(rows)
        )
        self.assertEqual([windows.locate(i) for i in range(len(windows))],
                         [(0, 0), (0, 5), (0, 7), (0, 9), (0, 11)])
        rgb, _, prompt = windows.pixels(0, 0)
        self.assertEqual(prompt, "first")
        np.testing.assert_array_equal(rgb["head"], [0] + [4] * 8)
        np.testing.assert_array_equal(windows.action_rows(0, 0), [1, 2, 3] + [4] * 29)
        self.assertEqual(windows.pixels(0, 11)[0]["head"][-1], 43)

    def test_short_segments_match_native_window_phases_and_repeat_last_stepped_row(self):
        config = recipe("arx_x5", frames=9, stride=4, frequency=4)
        profile = preset_profile(config)
        profile["views"] = [{"name": "head"}]
        for length, count, span in ((5, 1, 4), (8, 4, 4), (12, 4, 8), (32, 4, 28), (33, 1, 32)):
            with self.subTest(length=length):
                start = 11
                record = dict(path="episode", length=start + length, segments=[
                    dict(start=start, end=start + length - 1, instruction="segment"),
                ])
                manifest = dict(format="mbdf", episodes=[record], anchor_stride=1, options={})
                windows = Windows(manifest, config, profile)
                windows.open_episode = lambda _: SimpleNamespace(read_frames=lambda name, rows: np.array(rows))
                self.assertEqual([windows.locate(i) for i in range(len(windows))],
                                 [(0, start + i) for i in range(count)])
                for i in range(count):
                    anchor = start + i
                    rgb, _, _ = windows.pixels(0, anchor)
                    np.testing.assert_array_equal(rgb["head"], anchor + np.minimum(np.arange(0, 33, 4), span))
                    np.testing.assert_array_equal(windows.action_rows(0, anchor),
                                                  anchor + np.minimum(np.arange(1, 33), span))

    def test_task_weights_and_critical_density(self):
        config = recipe("arx_x5", frames=9, stride=4, frequency=4)
        critical = dict(fps=25, mixture=0.5, density_cap=3.0, protected_prefix=24)
        config["sampling"] = dict(task_weights={"a": 3.0}, critical_phase=critical)
        records = [dict(path="one", task="a", length=101, fps=25, critical_events=[[15, 19]]),
                   dict(path="two", task="b", length=301, fps=25, critical_events=[])]
        windows = Windows(dict(format="mbdf", episodes=records, anchor_stride=1, options={}),
                          config, preset_profile(config))
        actual = np.diff(np.r_[0, windows._critical_cdf(0)])
        self.assertGreater(actual[0], 1)
        self.assertLessEqual(actual.max(), 3 + 1e-12)
        self.assertAlmostEqual(actual.mean(), 1)
        self.assertIsNone(windows._critical_cdf(1))
        rng = np.random.default_rng(23)
        tasks = [windows.locate(windows.resample(0, rng))[0] for _ in range(4000)]
        self.assertAlmostEqual(tasks.count(0) / len(tasks), 0.75, delta=0.035)
        # A candidate with more late hits but worse protected-prefix exposure is rejected.
        anchors = np.arange(3)
        np.testing.assert_array_equal(
            critical_density(anchors, 12, np.arange(1, 9), [[1, 2], [9, 11]],
                             dict(mixture=0.5, density_cap=3.0, protected_prefix=2)), np.ones(3))

    def test_profile_masks_and_no_fabricated_eef(self):
        for name, robot, active in (
            ("robodojo_arx_x5", "arx_x5", 32), ("robotwin_aloha_ee", "aloha_agilex", 20),
            ("astribot_s1_base", "astribot_s1", 52), ("astribot_s1_4tasks", "astribot_s1", 29),
        ):
            with self.subTest(name=name):
                self.assertEqual(active_mask(preset_profile(recipe(robot, name))["action"]).sum(), active)
        arx_recipe = recipe("arx_x5")
        profile = preset_profile(arx_recipe)
        joints, valid = packed_joints(np.ones((3, 14)), ARX_JOINT)
        targets, mask = action_targets(profile, joints[1:], valid[1:], joints[0], valid[0], None)
        self.assertEqual(mask[0].sum(), 14)
        self.assertTrue((targets[~mask] == 0).all())
        exported, _ = export_profile(profile, arx_recipe, mask.any(axis=0))
        self.assertEqual(exported["rwi"]["action_dim"], 14)
        self.assertEqual(active_mask(exported["action"]).sum(), 14)

    def test_astribot_joint_wire_is_not_cartesian(self):
        values = np.arange(50, dtype=np.float32).reshape(2, 25)
        joints, valid = packed_joints(values, ASTRI_JOINT)
        np.testing.assert_array_equal(joints[:, ASTRI_JOINT], values)
        self.assertEqual(valid.sum(), 50)
        profile = preset_profile(recipe("astribot_s1", "astribot_s1_base"))
        targets, mask = action_targets(profile, joints[1:], valid[1:], joints[0], valid[0], None)
        self.assertEqual(mask.sum(), 25)
        np.testing.assert_allclose(targets[0, 50:52], np.full(2, 25))
        np.testing.assert_allclose(targets[0, 34:38], joints[1, 34:38])
        self.assertFalse(np.any(mask[:, 7:16]))

    def test_chassis_local_translation_and_wrapped_yaw(self):
        config = recipe("astribot_s1", "astribot_s1_base")
        profile = preset_profile(config)
        ref, action = np.zeros(55), np.zeros((1, 55))
        ref[52:55] = [1, 2, np.pi / 2]
        action[0, 52:55] = [3, 5, -np.pi + 0.25]
        valid = np.arange(55) >= 52
        out, mask = action_targets(profile, action, valid[None], ref, valid, None)
        np.testing.assert_allclose(out[0, 52:55], [3, -2, np.pi / 2 + 0.25])
        self.assertEqual(mask.sum(), 3)

    def test_camera_relative_pose_and_tool_frame(self):
        # Fixed 90-degree camera orientation and a translated camera.
        c = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        camera = np.eye(4)
        camera[:3, :3], camera[:3, 3] = c, [4, 3, 2]
        np.testing.assert_allclose(head_to_base(np.linalg.inv(camera)[:3], "opencv_world_to_camera"), camera)
        gl = camera @ np.diag([1, -1, -1, 1])
        np.testing.assert_allclose(head_to_base(gl, "gl_camera_to_world"), camera)
        np.testing.assert_allclose(pose6d(np.array([[0, 0, 0, 1, 0, 0, 0]]), tool_axes=True)[0, 3:],
                                   rotation6d(TOOL))
        profile = preset_profile(recipe("aloha_agilex"))
        reference = np.zeros(55, dtype=np.float32)
        reference[7:16] = [*np.zeros(3), *rotation6d(TOOL)]
        reference[24:33] = reference[7:16]
        targets = reference[None].copy()
        rotation = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        targets[0, 7:16] = [1, 2, 3, *rotation6d(rotation @ TOOL)]
        targets[0, 16] = 0.6
        valid = active_mask(profile["action"])
        out, mask = action_targets(profile, targets, valid[None], reference, valid, camera)
        np.testing.assert_allclose(out[0, 7:10], c.T @ [1, 2, 3])
        np.testing.assert_allclose(out[0, 10:16], rotation6d(c.T @ rotation @ c))
        self.assertAlmostEqual(float(out[0, 16]), 0.6)
        self.assertEqual(mask.sum(), 20)

    def test_prompt_once_and_timed_caption_boundaries(self):
        annotations = {
            "fine_en": [dict(instruction="Fine", start_frame=1, end_frame=3)],
            "coarse_en": [dict(instruction="Coarse", start_frame=0, end_frame=9)],
        }
        self.assertEqual(instruction_at(annotations, 3, ["fine_en", "coarse_en"]), "Fine")
        self.assertEqual(instruction_at(annotations, 4, ["fine_en", "coarse_en"]), "Coarse")
        template = "指令：{instruction}\n本体：Arx X5。\n动作：55维。"
        result = render_prompt(template, "Pick the block")
        self.assertEqual(render_prompt(template, result), result)
        self.assertEqual(render_prompt("{instruction}", "Pick the block"), "Pick the block")

    def test_global_and_stepwise_quantiles(self):
        class Windows:
            recipe = dict(normalization=dict(stepwise="eef", epsilon=0.001, clip=[-5, 5]))
            records = [{"length": 40}]

            def __len__(self):
                return 4

            def locate(self, index):
                return 0, index

            def action_rows(self, number, anchor):
                return np.arange(24) + anchor

            def labels(self, number, anchor):
                values = np.zeros((24, 55), dtype=np.float32)
                valid = np.zeros_like(values, dtype=bool)
                values[:, 7] = np.arange(24) * 100 + anchor
                rows = self.action_rows(number, anchor)
                values[:, 16] = np.where(rows >= 25, 100 * (rows - 24), rows)
                valid[:, [7, 16]] = True
                return values, valid

        windows = Windows()
        windows.profile = preset_profile(recipe("aloha_agilex"))
        with TemporaryDirectory() as directory:
            stats = fit(windows, Path(directory))
        center, scale, use = stats_arrays(stats)
        np.testing.assert_allclose(center[:, 7], np.arange(24)*100 + 1.5)
        unique = np.r_[np.arange(25), 100, 200]
        bounds = np.quantile(unique, [0.01, 0.99])
        np.testing.assert_allclose(center[:, 16], bounds.mean())
        np.testing.assert_allclose(scale[:, 16], np.diff(bounds)[0] / 2)
        self.assertTrue((scale[:, 7] > 1.4).all())
        self.assertFalse(use[:, 0].any())
        self.assertTrue((scale[:, 0] == 1).all())

    def test_import_frozen_legacy_and_native_stats(self):
        config = recipe("aloha_agilex")
        config["normalization"] = dict(stepwise="eef", epsilon=0.001, clip=[-5, 5])
        profile = preset_profile(config)
        lo = np.tile(np.arange(24)[:, None], (1, 55))
        legacy = dict(cobot_magic=dict(action_norm=dict(
            global_={"q99": dict(action_min=[0] * 55, action_max=[10] * 55)},
            stepwise={"q99": dict(action_min=lo.tolist(), action_max=(lo + 2).tolist())},
        )))
        scopes = legacy["cobot_magic"]["action_norm"]
        scopes["global"] = scopes.pop("global_")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.json"
            path.write_text(json.dumps(legacy))
            native = import_stats(path, config, profile)
            path.write_text(json.dumps(native))
            self.assertEqual(import_stats(path, config, profile), native)
        center, scale, use = stats_arrays(native)
        np.testing.assert_allclose(center[:, 7], np.arange(24) + 1)
        np.testing.assert_allclose(scale[:, 16], 5)
        self.assertTrue(use[:, 16].all())
        self.assertFalse(use[:, 0].any())

    def test_prepare_writes_caption_metadata_and_frozen_stats_identity(self):
        config = recipe("aloha_agilex")
        config["normalization"] = dict(epsilon=0.001, stepwise="none")
        profile = preset_profile(config)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            episode_path = data / "episode"
            episode_path.mkdir(parents=True)
            (episode_path / "state.pt").touch()
            frozen = root / "stats.json"
            frozen.write_text(json.dumps(dict(center=[1] * 55, scale=[2] * 55,
                                             mask=[True] * 55, epsilon=0.001)))
            metadata = root / "episodes.json"
            metadata.write_text(json.dumps({
                "episode": {"task": "example", "critical_events": [[10, 20]],
                            "segments": [{"start": 2, "end": 19, "instruction": "test"}]},
            }))
            output = root / "out"
            args = SimpleNamespace(
                format="mbdf", data=data, output=output, stats_file=frozen, dataset_id="fixture",
                label_source=None, caption_level=None, instruction=None, mbdf_root=None,
                joint_slots=None, camera_key=None, anchor_stride=1, episodes_json=metadata,
                events_json=None,
            )
            values = np.zeros((20, 55))
            valid = np.ones_like(values, dtype=bool)
            episode = Episode(values, valid, values, valid, None, None, None)
            with patch("motubrain_sft.readers.mbdf.open_episode", return_value=episode):
                prepare(args, config, profile)
            manifest = json.loads((output / "dataset.json").read_text())
            self.assertEqual(manifest["statistics"], dict(source="frozen", sha256=sha256(frozen)))
            self.assertEqual(manifest["stats_sha256"], sha256(output / "action_normalization.json"))
            self.assertEqual(manifest["episodes"][0]["critical_events"], [[10, 20]])
            self.assertEqual(Windows(manifest, config, profile).prompt(0, 2), "test")


if __name__ == "__main__":
    unittest.main()
