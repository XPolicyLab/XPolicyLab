"""Regression coverage for the published vision inputs and Responses transport."""
import base64
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from XPolicyLab.policy.MateBot.astra import AstraPlanner, MODEL
from XPolicyLab.policy.MateBot.visual_grounding import triangulate


def camera(origin):
    return {
        "width": 640, "height": 480,
        "intrinsic_matrix": [[400, 0, 320], [0, 400, 240], [0, 0, 1]],
        "extrinsic_matrix": [[1, 0, 0, origin], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]],
    }


class PublicToolsTests(unittest.TestCase):
    def test_two_rgb_views_triangulate_and_reject_an_inconsistent_match(self):
        cameras = {"cam_head": camera(0), "cam_right_wrist": camera(0.08)}
        matches = {"cam_head": [320, 240], "cam_right_wrist": [160, 240]}
        self.assertEqual(triangulate(cameras, matches)["xyz"], [0.0, 0.0, 0.8])
        matches["cam_right_wrist"][1] += 25
        with self.assertRaisesRegex(ValueError, "reprojection"):
            triangulate(cameras, matches)

    def test_responses_receives_all_rgb_frames_without_codex(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rgb = {"cam_head": b"head", "cam_left_wrist": b"left", "cam_right_wrist": b"right"}
            (root / "obs").mkdir()
            for name, value in rgb.items():
                (root / "obs" / f"{name}.jpg").write_bytes(value)
            state = {"right_ee_joint_state": [1]}
            (root / "obs.json").write_text(json.dumps({
                "episode": 1, "step": 1, "instruction": "Fixture",
                "state": state, "observed_ee_poses_xyz_wxyz": {},
                "cameras": {name: camera(0) for name in rgb},
            }))

            def reply(request, timeout):
                request_body = json.loads(request.data)
                self.assertEqual(request_body["model"], MODEL)
                inputs = request_body["input"][0]["content"]
                images = [base64.b64decode(item["image_url"].split(",", 1)[1])
                          for item in inputs if item["type"] == "input_image"]
                self.assertEqual(images, list(rgb.values()))
                response = io.BytesIO(json.dumps({
                    "model": MODEL, "id": "fixture", "status": "completed", "output": [
                        {"type": "function_call", "name": "frame_action", "call_id": "fixture",
                         "arguments": '{"op": "submit", "nodes": [{"arm": "right", "grip": 1, "steps": 1}]}'}
                    ],
                }).encode())
                response.headers = {"x-request-id": "fixture"}
                return response

            with patch.dict(os.environ, {"MATEBOT_ASTRA_TRANSPORT": "responses", "OPENAI_API_KEY": "test",
                                         "EVAL_ENV_TYPE": "debug", "OPENCC_BIN": "/nonexistent/opencc",
                                         "MATEBOT_TOOL_BACKEND": "framework",
                                         "MATEBOT_CODEX_BIN": "/nonexistent/codex"}), patch(
                "XPolicyLab.policy.MateBot.astra.urlopen", side_effect=reply
            ) as request:
                planner = AstraPlanner(root)
                self.assertIsNone(planner.codex)
                self.assertIsNone(planner.opencc_cli)
                self.assertEqual(planner.plan(1, 1, 10), {"steps": [state]})
                request.assert_called_once()

    def test_framework_memory_and_unclear_feedback_are_episode_local(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "EVAL_ENV_TYPE": "debug", "MATEBOT_ASTRA_TRANSPORT": "responses",
            "MATEBOT_TOOL_BACKEND": "framework", "OPENAI_API_KEY": "test",
        }):
            planner = AstraPlanner(Path(directory))
            planner._start(1, {})
            planner._action({"op": "remember", "note": "one item verified"}, 10)
            self.assertEqual(planner._action({"op": "recall"}, 10)["result"]["content"], "one item verified")
            planner.last_motion = {"step": 1}
            with self.assertRaisesRegex(ValueError, "unclear"):
                planner._action({"op": "submit", "feedback": {"finding": "unclear", "evidence": "occluded"}}, 10)
            self.assertFalse((planner.work / "submitted.json").exists())
            planner._start(2, {})
            self.assertEqual(planner._action({"op": "recall"}, 10)["result"]["content"], "")
