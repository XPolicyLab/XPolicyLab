"""Nested observation envelopes must reach adapters as decoded RGB arrays."""

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from client_server.ws.model_server import PolicyServer
from client_server.ws.protocol.codec import decode_envelope, encode_frame
from client_server.ws.protocol.messages import MessageType
from client_server.ws.protocol.schemas import Frame
from XPolicyLab.utils import process_data
from XPolicyLab.utils.process_data import decode_image_bit, decode_obs_images, encode_image_bit


BATCH = "__xpolicylab_batch_observations__"
HISTORY = "__g05_history_observations__"


class ObservationDecodingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.rgb = np.full((8, 12, 3), [220, 30, 10], np.uint8)
        self.bits = encode_image_bit(self.rgb)
        # Reproduce the historical byte format only as an in-memory decoder
        # fixture. Production writers always use encode_image_bit.
        ok, legacy = cv2.imencode(".jpg", self.rgb)
        self.assertTrue(ok)
        self.legacy_bits = legacy.tobytes()

    def observation(self, value):
        return {"vision": {"head": {"color": value}}}

    def test_empty_image_sequence_keeps_empty_array_contract(self):
        decoded = decode_image_bit([])
        self.assertEqual(decoded.shape, (0,))
        self.assertEqual(decoded.dtype, np.uint8)

    def test_image_sequence_is_a_contiguous_uint8_stack(self):
        decoded = decode_image_bit([self.bits, self.bits])
        self.assertEqual(decoded.shape, (2, *self.rgb.shape))
        self.assertEqual(decoded.dtype, np.uint8)
        self.assertTrue(decoded.flags.c_contiguous)
        np.testing.assert_allclose(decoded[0], self.rgb, atol=3)

    def test_standard_frame_falls_back_without_rgb_decode_flag(self):
        with patch.object(process_data.cv2, "IMREAD_COLOR_RGB", None):
            decoded = decode_image_bit(self.bits)

        np.testing.assert_allclose(decoded, self.rgb, atol=3)

    def test_image_sequence_rejects_midstream_shape_mismatch(self):
        different_shape = encode_image_bit(np.zeros((9, 12, 3), np.uint8))

        with self.assertRaisesRegex(ValueError, r"^all input arrays must have the same shape$"):
            decode_image_bit([self.bits, different_shape, self.bits])

    def test_image_sequence_reports_corrupted_frame_index(self):
        with self.assertRaisesRegex(ValueError, r"^Frame 2: Failed to decode image bits"):
            decode_image_bit([self.bits, self.bits, b"not a JPEG"])

    def test_nested_envelopes_decode_without_changing_other_metadata(self):
        state = np.arange(7)
        depth = np.ones((8, 12), np.float32)
        untouched = self.observation(self.bits)
        obs = self.observation(self.rgb)
        obs[HISTORY] = (self.observation(self.bits), self.observation(np.frombuffer(self.bits, np.uint8)),
                        self.observation(self.legacy_bits))
        obs["vision"]["head"]["depth"] = depth
        obs["state"] = state
        obs["metadata"] = untouched
        payload = {BATCH: [obs], "env_idx_list": [7]}
        self.assertIs(decode_obs_images(payload), payload)
        self.assertIs(obs["vision"]["head"]["color"], self.rgb)
        self.assertIs(obs["vision"]["head"]["depth"], depth)
        self.assertIs(obs["state"], state)
        self.assertIs(obs["metadata"]["vision"]["head"]["color"], self.bits)
        self.assertEqual(payload["env_idx_list"], [7])
        for frame in obs[HISTORY]:
            np.testing.assert_allclose(frame["vision"]["head"]["color"], self.rgb, atol=3)
        decoded = obs[HISTORY][0]["vision"]["head"]["color"]
        decode_obs_images(payload)
        self.assertIs(obs[HISTORY][0]["vision"]["head"]["color"], decoded)

    async def test_standard_and_custom_rpcs_decode_history_before_g05_formatting(self):
        path = Path(__file__).resolve().parents[1] / "policy/G05/model.py"
        function = next(node for node in ast.parse(path.read_text()).body
                        if isinstance(node, ast.FunctionDef) and node.name == "_as_chw_uint8")
        namespace = {"np": np}
        exec(compile(ast.Module([function], type_ignores=[]), str(path), "exec"), namespace)
        format_image = namespace["_as_chw_uint8"]
        for method in ("update_obs", "update_obs_batch", "step"):
            for format_name, value in (("plain", self.rgb), ("standard", self.bits), ("legacy", self.legacy_bits)):
                with self.subTest(method=method, format=format_name):
                    obs = self.observation(value)
                    obs[HISTORY] = [self.observation(self.bits), self.observation(self.rgb),
                                    self.observation(self.legacy_bits)]
                    payload = [obs] if method == "update_obs_batch" else {BATCH: [obs]}
                    seen = []

                    def capture(value):
                        seen.append(value)
                        rows = value if isinstance(value, list) else value[BATCH]
                        for row in rows:
                            for frame in [row, *row[HISTORY]]:
                                image = frame["vision"]["head"]["color"]
                                np.testing.assert_allclose(format_image(image), self.rgb.transpose(2, 0, 1), atol=3)
                        return True

                    server = PolicyServer(SimpleNamespace(**{method: capture}))
                    frame = Frame(message_type=MessageType.CALL, request_id="nested",
                                  evaluation_id="decode-test", payload={"func_name": method, "obs": payload})
                    # Include the real wire codec, which removes Python object aliasing.
                    response = await server.process_frame(decode_envelope(encode_frame(frame)))
                    self.assertEqual(response.message_type, MessageType.CALL_RESULT, response.payload)
                    self.assertIs(response.payload["result"], True)
                    self.assertEqual(len(seen), 1)

    async def test_invalid_history_is_rejected_before_model_dispatch(self):
        capture = Mock()
        server = PolicyServer(SimpleNamespace(step=capture))
        frame = Frame(message_type=MessageType.CALL, request_id="invalid-history",
                      evaluation_id="decode-test", payload={"func_name": "step", "obs": {
                          HISTORY: [self.observation(b"not an image")],
                      }})
        response = await server.process_frame(frame)
        self.assertEqual(response.message_type, MessageType.ERROR)
        capture.assert_not_called()
