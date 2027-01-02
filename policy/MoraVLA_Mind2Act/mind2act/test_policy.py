"""CPU tests for the public Mind2Act packet, history and TCP contracts."""

import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch

from .camera_pitch import infer_head_pitch
from .grip_preload import Preload
from .policy import Mind2ActPolicy, noise_for, world_tcp
from .public_memory import CAMERAS, PublicMemory, measured_vector, training_opening, prompt


def observation(pitch=35):
    head = np.full((3, 480, 640), 160, np.uint8)
    for col in (77, 526):
        head[:, 400 if pitch == 30 else 435 :, col : col + 37] = 9
    return dict(
        frequency=30,
        embodiment_type="robodojo",
        task="Pick up the block.",
        images={key: head.copy() for key in CAMERAS},
        state={
            side + "_" + kind: value
            for side in ("left", "right")
            for kind, value in (
                ("arm", np.array([0, 1.13, 1.74, -1.13, 0, 0], np.float32)),
                ("gripper", np.array([32 / 54])),
            )
        },
    )


class AdapterTests(unittest.TestCase):
    def test_packet(self):
        for key, value in (("frequency", 25), ("task", " "), ("embodiment_type", "unknown")):
            with self.assertRaises(ValueError):
                measured_vector({**observation(), key: value})
        wire = observation()
        wire["images"]["cam_left_wrist"] = np.zeros((480, 640, 3), np.uint8)
        with self.assertRaises(ValueError):
            measured_vector(wire)
        wire = observation()
        wire["state"]["left_arm"][2] = np.nan
        with self.assertRaises(ValueError):
            measured_vector(wire)

    def test_memory_and_reset(self):
        mem = PublicMemory()
        mem.observe(observation(35))
        self.assertEqual(mem.pitch, 35)
        nominal = np.tile(np.linspace(0.1, 0.9, 50)[:, None], (1, 14))
        mem.remember_plan(nominal)
        mem.observe(observation(30))
        self.assertEqual(mem.pitch, 35)
        self.assertEqual(len(mem.measured), 51)
        for i in (1, 2, 48, 49):
            self.assertAlmostEqual(mem.measured[i][0][0], nominal[i - 1, 0] - i / 50 * 0.9)
            self.assertAlmostEqual(mem.measured[i][0][6], nominal[i - 1, 6] + i / 50 * (0.5 - 0.9))
        self.assertEqual(mem.current[0][6], 0.5)
        for _ in range(12):
            mem.remember_plan(nominal)
            mem.observe(observation())
        self.assertEqual(len(mem.measured), 601)
        with patch(
            "XPolicyLab.policy.MoraVLA_Mind2Act.mind2act.public_memory.History.encode",
            return_value=SimpleNamespace(key_states_age_s=torch.zeros(1, 600)),
        ) as encode:
            mem.batch(observation(), None, None, None, device="cpu")
            self.assertEqual(encode.call_args.args[1], [0, 50, 200, 350, 500])
        mem.reset()
        self.assertFalse(mem.measured)
        self.assertFalse(mem.heads)
        self.assertIsNone(mem.plan)
        mem.observe(observation(30))
        self.assertEqual(mem.pitch, 30)
        self.assertEqual(infer_head_pitch(np.zeros((3, 480, 640), np.uint8))[0], 30)

    def test_grip_convention(self):
        self.assertAlmostEqual(training_opening(32 / 54), 0.5)
        self.assertEqual(training_opening(0), 0)
        self.assertEqual(training_opening(1), 1)
        x = np.ones((50, 14), np.float32)
        x[1:30, 6] = 0.5
        y = Preload([1.0, 1.0]).convert(x, 50)
        self.assertAlmostEqual(float(y[12, 6]), (22 - 3.5 + 10) / 54)
        self.assertEqual(y[-1, 6], 1)
        np.testing.assert_array_equal(y[:, 13], 1)

    def test_zero_delta_tcp(self):
        stats = {"actions.eef": {"std": [1.0] * 20}}
        for pitch in (30, 35):
            mem = PublicMemory(pitch)
            mem.observe(observation())
            pred = np.zeros((50, 3, 50), np.float32)
            pred[:, :2, [3, 7]] = 1
            pred[:, :2, 25] = 0.7
            tcp = world_tcp(pred, mem.current[1], mem.camera, stats)
            for i, s in enumerate(("left", "right")):
                np.testing.assert_allclose(
                    tcp[0, 10 * i : 10 * i + 3], mem.state[s + "_ee_pose"][:3], atol=1e-6
                )
                self.assertAlmostEqual(tcp[0, 10 * i + 9], 0.7)

    def test_prompt_and_noise(self):
        class Tokens:
            def encode(self, text, **kwargs):
                self.text = text
                return SimpleNamespace(ids=[42], char_to_token=lambda i: 0)

            def token_to_id(self, token):
                return 42

        t = Tokens()
        prompt("Move.", 200, torch.tensor([[1, 22, 30], [1, 8, 8]] + [[1, 22, 30]] * 3), t, [0, 50])
        self.assertIn("Head camera, 5 s before:", t.text)
        self.assertEqual(t.text.count("<|fim_pad|>"), 40)
        self.assertLess(t.text.index("<|proprio_end|>"), t.text.index("Instruction:"))
        self.assertTrue(torch.equal(noise_for("Move.", 0), noise_for("Move.", 0)))
        self.assertFalse(torch.equal(noise_for("Move.", 0), noise_for("Move.", 50)))

    def test_rpc_lifecycle(self):
        model = Mind2ActPolicy.__new__(Mind2ActPolicy)
        model.public = PublicMemory()
        model.reset()
        with self.assertRaises(RuntimeError):
            model.get_action()
        model.update_obs(observation())
        with self.assertRaises(RuntimeError):
            model.update_obs(observation())
        model.reset()
        self.assertIsNone(model.obs)
        self.assertIsNone(model.output.previous)
        self.assertIsNone(model.preload)
