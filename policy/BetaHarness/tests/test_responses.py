"""Exercise the installed transport, without a simulator or live model."""
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx
import numpy as np

from XPolicyLab.policy.BetaHarness import deploy, review_gateway
from XPolicyLab.policy.BetaHarness.episode_runtime import OfficialAdapter
from betaharness.codex_projection import (
    EVICT_BATCH, MAX_IMAGES, NAMESPACE, OMITTED, ResponsesView, _unsupported_key, relay_response,
)
from betaharness.hosts.xpolicylab_bridge import STATUS_KEY
from betaharness.public_receipt import STAGED_BODY_BYTES
from betaharness.responses_transport import EpisodeLog, client_for


class PublicContract(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[90., 0, 16], [0, 91., 12], [0, 0, 1.]])
        self.transform = np.eye(4)
        self.transform[0, 3] = .2
        self.camera = dict(color=np.zeros((24, 32, 3), np.uint8), intrinsic_matrix=self.k,
                           extrinsics_matrix=self.transform, ignored="not public")
        self.obs = dict(extra_info={"detailed_instruction": "Public input."},
                        state={k: np.zeros(d) for k, d in deploy.joint_widths().items()},
                        vision={"cam_head": self.camera})

    def view(self, lag=0):
        frame = deploy.public_frame(deploy.public_frame(self.obs))
        frame["additional_info"] = {STATUS_KEY: dict(step=2, pictures_behind=lag)}
        return OfficialAdapter.project_observation(frame)["vision"]["cam_head"]

    def test_valid_and_encoded(self):
        for alias in ("extrinsics_matrix", "extrinsic_matrix"):
            with self.subTest(alias=alias):
                if alias == "extrinsic_matrix":
                    self.camera[alias] = self.camera.pop("extrinsics_matrix")
                meta = self.view()["calibration"]
                self.assertEqual(meta["intrinsic_matrix"], self.k.tolist())
                self.assertEqual(meta["extrinsic_matrix"], self.transform.tolist())
                self.assertNotIn("calibration", self.view(1))
        self.camera["color"] = b"encoded"
        wire = deploy.public_frame(self.obs)["vision"]["cam_head"]
        self.k[0, 0] = 0
        self.assertEqual(wire["intrinsic_matrix"][0, 0], 90)
        self.assertEqual(set(wire), {"color", "intrinsic_matrix", "extrinsic_matrix"})

    def test_fallback(self):
        self.camera["extrinsic_matrix"] = np.eye(4)
        self.assertNotIn("calibration", self.view())
        del self.camera["extrinsic_matrix"]
        for t in (np.zeros((3, 4)), np.eye(4), np.diag([1., 1., -1., 1.]), np.eye(4) * np.nan,
                  [[[]]], "invalid", None):
            self.camera["extrinsics_matrix"] = t
            self.assertNotIn("calibration", self.view())

    def test_environment_schema_precedes_dispatch(self):
        events = []
        env = SimpleNamespace(robot_action_dim_info={"arm_dim": [5, 6], "ee_dim": [1, 1]},
                              deploy_cfg={"action_type": "joint"}, is_episode_end=lambda: False,
                              get_obs=lambda: self.obs, take_action=lambda _: self.fail("invalid dispatch"))

        def call(func_name, **kwargs):
            events.append(func_name)
            return [self.obs["state"]]
        with self.assertRaises(ValueError):
            deploy.eval_one_episode(env, SimpleNamespace(call=call))
        self.assertEqual(events, ["reset", "update_obs", "get_action", "reset"])


class Transport(unittest.TestCase):
    def test_review_snapshot_and_drift(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, TEST_AUTH="fixture-credential"):
            log = EpisodeLog(Path(d), "TEST_AUTH")
            answer = dict(status="completed", model="gpt-6.3-astra-2026-12-01", system_fingerprint="fp_a",
                          output=[dict(type="message", role="assistant",
                                       content=[dict(type="output_text", text="{}")])])

            def once():
                mock = httpx.MockTransport(lambda req: httpx.Response(200, json=answer))
                with patch.object(review_gateway, "client_for", return_value=httpx.Client(transport=mock)):
                    return review_gateway._turn("https://service.invalid", "TEST_AUTH", [], {},
                                               time.monotonic()+2, threading.Event(), {"turns": 0}, log)
            self.assertEqual(once(), "{}")
            answer.update(model="gpt-6.3-astra-2026-12-02", system_fingerprint="fp_b")
            self.assertEqual(once(), "{}")
            answer.pop("system_fingerprint")
            self.assertEqual(once(), "{}")
            rows = [json.loads(s) for s in log.path.read_text().splitlines()]
            data = [r for r in rows if r["event"] == "completed"]
            self.assertEqual(data[0]["model"], "gpt-6.3-astra-2026-12-01")
            self.assertEqual(data[1]["drift_warning"], ["model", "system_fingerprint"])
            self.assertIsNone(data[2]["system_fingerprint"])
            self.assertNotIn("fixture-credential", log.path.read_text())
            answer["status"] = "incomplete"
            with self.assertRaises(ValueError):
                once()
            answer["status"] = "completed"
            for value in ("", "   ", None, 12, "line\nbreak"):
                answer.update(model=value)
                with self.assertRaises(ValueError):
                    once()

    def test_proxy_and_redirect_policy(self):
        with patch("betaharness.responses_transport.httpx.Client") as make:
            client_for("https://service.invalid/v1/responses", 1)
            self.assertTrue(make.call_args.kwargs["trust_env"])
            self.assertFalse(make.call_args.kwargs["follow_redirects"])
            self.assertTrue(make.call_args.kwargs["verify"].check_hostname)
            client_for("http://127.0.0.1:8123/v1/responses", 1)
            self.assertFalse(make.call_args.kwargs["trust_env"])
        for url in ("http://service.invalid", "https://u:p@example.invalid", "https://x.invalid?secret=1"):
            with self.assertRaises(ValueError):
                client_for(url, 1)

    def test_specific_cache_key_rejection_only(self):
        error = {"error": dict(param="prompt_cache_key", code="unsupported_parameter")}
        self.assertTrue(_unsupported_key(httpx.Response(400, json=error)))
        for status in (301, 401, 429, 503):
            self.assertFalse(_unsupported_key(httpx.Response(status, json=error)))
        error["error"]["param"] = "input"
        self.assertFalse(_unsupported_key(httpx.Response(422, json=error)))

    def test_meter_before_client_disconnect(self):
        completed = []
        response = io.BytesIO(b'data: {"type":"response.completed","response":{"status":"completed",'
                              b'"usage":{"input_tokens":100},"output":[]}}\n\n')
        class Broken:
            def write(self, _):
                raise BrokenPipeError()
        with self.assertRaises(BrokenPipeError):
            relay_response(response, Broken(), None, completed.append)
        self.assertEqual(completed, [{"input_tokens": 100}])


class History(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.paths = {}
        for name in deploy.CAMERAS:
            p = Path(self.folder.name) / name
            p.write_bytes(name.encode())
            self.paths[name] = p
        self.revision = 0
        self.kit = SimpleNamespace(get_tools_spec=lambda: [], initial_images=self.paths,
                                   context=SimpleNamespace(view=lambda: dict(revision=self.revision)))
        self.view = self.new()
        self.items = []

    def new(self):
        view = ResponsesView("Synthetic", self.kit)
        self.addCleanup(view.bindings.close)
        return view

    def add(self, ordinal, data):
        cid = "id_" + str(ordinal)
        args = {"code": "pass"}
        call = dict(type="function_call", namespace=NAMESPACE, name="python", call_id=cid)
        bound = self.view.bindings.authorize(cid, "python", args)
        self.view.bindings.consume("python", bound)
        self.view.model_turns[cid] = [
            dict(type="reasoning", encrypted_content="opaque" + str(ordinal)),
            dict(call, arguments=json.dumps(args))]
        receipt = self.view.bindings.record(cid, "python", {"cell": ordinal}, data)
        self.items += [dict(call, arguments=json.dumps(bound)),
                       dict(type="function_call_output", call_id=cid,
                            output=[dict(type="input_text", text=json.dumps(receipt))])]
        self.revision = ordinal
        return self.view.project({"input": self.items})[0]

    def test_quantized_append_across_segments(self):
        before = self.view.project({"input": []})[0]
        for n in range(1, 51):
            current = self.add(n, [bytes([n]) * 128] * 2)
            out = json.loads(current)
            self.assertFalse(out["store"])
            self.assertNotIn("previous_response_id", out)
            self.assertLessEqual(current.count(b'"type":"input_image"'), MAX_IMAGES)
            self.assertLessEqual(len(current), STAGED_BODY_BYTES)
            self.assertTrue(out["input"][-1]["output"][-1]["text"].endswith('{"revision":'+str(n)+'}'))
            if current.count(OMITTED["text"].encode()) != before.count(OMITTED["text"].encode()):
                self.assertEqual(current.count(OMITTED["text"].encode()),
                                 before.count(OMITTED["text"].encode()) + EVICT_BATCH)
                self.assertEqual(out["input"][:2], json.loads(before)["input"][:2])
            else:
                self.assertTrue(current.startswith(before[:-2]+b","))
            self.revision += 1
            self.assertEqual(self.view.project({"input": self.items})[0], current)
            if n % 24 == 0:
                self.view.segment_rollover = True
                self.view.new_segment()
                self.items.clear()
                self.assertEqual(self.view.project({"input": []})[0], current)
            before = current
        self.assertGreater(self.view.eviction_rounds, 1)

    def test_reset_and_disable(self):
        with patch.dict(os.environ, BETAHARNESS_PROMPT_CACHE_KEY="auto"):
            a, b = self.new(), self.new()
            self.assertNotEqual(a.cache_key, b.cache_key)
        with patch.dict(os.environ, BETAHARNESS_PROMPT_CACHE_KEY="0"):
            body = self.new().project({"input": []})[0]
            self.assertNotIn("prompt_cache_key", json.loads(body))
