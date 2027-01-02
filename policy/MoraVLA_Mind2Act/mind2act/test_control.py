"""Offline regression tests for the X5 post-IK control path."""

import unittest
from unittest.mock import patch
import numpy as np
from .drag_release import release
from .mind2act_x5_kinematics import _quaternion_matrix
from .push_clearance import approach, offsets, refine, grasp_z, CLEARANCE_MM
from .stock_endpoint import ARMS, MAX_ADVANCE_MM, _kinematics, _tcp_mm, adapt_chunk


def render(q):
    # The official client looks ahead only inside the current RPC packet.
    phase = np.arange(4, dtype=float)[None, None, :, None] / 4.0
    nxt = np.concatenate((q[:, 1:], q[:, -1:]), axis=1)
    return (q[:, :, None] + (nxt - q)[:, :, None] * phase).reshape(len(q), -1, 12)


def ramp(step=0.004):
    x = np.zeros((50, 14), dtype=np.float32)
    x[:, 0] = np.arange(1, 51) * step
    x[:, 6] = np.linspace(0.0, 1.0, 50)
    x[:, 13] = 1.0 - x[:, 6]
    return x


class TailTests(unittest.TestCase):
    def pair(self, x, start=None):
        if start is None:
            start = np.zeros(12)
        source = x.copy()
        a, b = (adapt_chunk(x, start, k) for k in ("fit", "fit_tail"))
        np.testing.assert_array_equal(x, source)
        np.testing.assert_array_equal(b[:-5], a[:-5])
        np.testing.assert_array_equal(b[-1], x[-1])
        np.testing.assert_array_equal(b[:, [6, 13]], x[:, [6, 13]])
        q = x[:, ARMS]
        p = np.vstack([start, q[:-1]])
        self.assertTrue(np.all(b[:, ARMS] >= np.minimum(q, p) - 1.0e-7))
        self.assertTrue(np.all(b[:, ARMS] <= np.maximum(q, p) + 1.0e-7))
        return a, b

    def test_ramp(self):
        a, b = self.pair(ramp())
        peak = lambda y: abs(np.diff(y[-6:, 0])).max() * 250
        self.assertGreater(peak(a), 1.9)
        self.assertLess(peak(b), 1.35)
        self.assertTrue(np.all(b[-5:-1, 0] > a[-5:-1, 0]))
        wire = render(b[None, :, ARMS].astype(float))
        np.testing.assert_array_equal(wire[0, -4:], np.tile(b[-1, ARMS], (4, 1)))

    def test_pause_reverse_and_short(self):
        for x in (ramp()[:3], ramp(0), ramp()[:6]):
            np.testing.assert_array_equal(*self.pair(x))
        for end in (0.0, -0.004, -0.04):
            x = ramp()
            x[-1, 0] = x[-2, 0] + end
            np.testing.assert_array_equal(*self.pair(x))
        x = ramp()
        x[-3, 0] = x[-4, 0] - 0.001
        a, b = self.pair(x)
        np.testing.assert_array_equal(a[:-2], b[:-2])

    def test_tcp_vs_scalar_fk(self):
        q = np.random.default_rng(90).uniform(-1.0, 1.0, size=(8, 12))
        for qq, pair in zip(q, _tcp_mm(q)):
            for side, arm, xyz in zip(("left", "right"), qq.reshape(2, 6), pair):
                pose = _kinematics().flange_pose(side, arm)
                expected = 1000.0 * pose[:3] + 145.0 * _quaternion_matrix(pose[3:])[:, 0]
                np.testing.assert_allclose(xyz, expected, rtol=0, atol=1.0e-8)

    def test_multi_joint_and_fast_motion(self):
        rng = np.random.default_rng(100)
        for i in range(24):
            x = ramp(0.04)
            if i:
                speed = rng.uniform(-0.02, 0.02, size=(1, 12))
                delta = rng.normal(speed, 0.002 if i % 2 else 0.03, size=(50, 12))
                x[:, ARMS] = np.cumsum(delta, axis=0)
            a, b = self.pair(x)
            wire = render(np.stack([a, b])[:, -7:, ARMS].astype(float))
            old, new = _tcp_mm(wire)
            self.assertLessEqual(np.linalg.norm(new - old, axis=-1).max(), MAX_ADVANCE_MM + 1.0e-6)
            for order in (1, 2):

                def peaks(z):
                    diff = np.diff(z, n=order, axis=0)[5 - order :]
                    return np.linalg.norm(diff, axis=-1).max(axis=0)

                self.assertTrue(np.all(peaks(new) <= peaks(old) + 1.0e-6))


class ReleaseTests(unittest.TestCase):
    def test_drag_only(self):
        native = np.ones((50, 14), np.float32)
        native[:20, 6] = 0.4
        baseline = native.copy()
        baseline[:20, 6] = (44.0 * 0.4 - 3.5 + 10.0) / 54.0
        tcp = np.zeros((50, 2, 3))
        tcp[:, 0, 1] = np.arange(50) * 4.0
        with patch(__package__ + ".drag_release._tcp_mm", return_value=tcp):
            np.testing.assert_array_equal(release(native, baseline), baseline)
            tcp[19:, 0, 1] = tcp[18, 0, 1] + 1.0
            y = release(native, baseline)
            np.testing.assert_array_equal(np.flatnonzero(np.any(y != baseline, axis=1)), [20, 21])
            self.assertGreaterEqual(y[:, 6].min(), baseline[:, 6].min())
            np.testing.assert_array_equal(
                y[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13]],
                baseline[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13]],
            )
            tcp[:, 0, 2] = np.arange(50) * 2.0
            np.testing.assert_array_equal(release(native, baseline), baseline)
            tcp[:] = 0.0
            np.testing.assert_array_equal(release(native, baseline), baseline)


def sweep():
    p = np.zeros((50, 3))
    p[:, 2] = np.interp(np.arange(50), [0, 8, 18, 30, 40, 49], [900, 930, 850, 850, 920, 920])
    p[:, 0] = np.interp(np.arange(50), [18, 30], [0, 50])
    return p


class ClearanceTests(unittest.TestCase):
    def test_wide_approach(self):
        x = np.zeros((50, 14))
        x[:, 6] = np.linspace(40.0, 32.0, 50) / 44.0
        p = sweep()
        p[:9, 2] = 930.0
        with patch(__package__ + ".push_clearance._tcp_mm", return_value=np.stack([p, p], axis=1)):
            z = grasp_z(x, [0.9, 0.0])
            self.assertEqual(float(z.min()), -6.0)
            self.assertEqual(float(z[0, 0]), 0.0)
            self.assertTrue((z[:, 1] == 0).all())
            self.assertFalse(grasp_z(x, [1.0, 0.0]).any())
            x[:, 6] = 0.9
            self.assertFalse(grasp_z(x, [0.9, 0.0]).any())

    def test_sweep(self):
        p = sweep()
        shift = approach(p)
        self.assertTrue(np.all(shift[:, 0] <= 0))
        self.assertAlmostEqual(float(shift[:, 0].min()), -CLEARANCE_MM)
        self.assertTrue((shift[:9] == 0).all() and (shift[30:] == 0).all())
        self.assertTrue((np.diff((p[:, :2] + shift)[18:31, 0]) > 0).all())
        p[:, 0] *= -1.0
        np.testing.assert_allclose(approach(p), -shift)

    def test_guard(self):
        p = sweep()
        self.assertIsNone(approach(np.zeros_like(p)))
        p[:, 0] = 0.0
        self.assertIsNone(approach(p))
        x = np.zeros((50, 14))
        with patch(__package__ + ".push_clearance._tcp_mm", return_value=np.stack([sweep(), sweep()], 1)):
            self.assertFalse(offsets(x, [0.1, 0.1]).any())
            x[32, 6] = 0.2
            s = offsets(x, [0.0, 0.0])
            self.assertFalse(s[:, 0].any())
            self.assertTrue(s[:, 1].any())
            x[32, 6] = 0.0
            x[:, 13] = 0.8

            class Unreachable:
                def convert(self, *a):
                    return np.ones_like(x), dict(left={"held_rows": 1})

            state = dict(left_ee_joint_state=[0.0], right_ee_joint_state=[0.0])
            y, _, d = refine(Unreachable(), np.zeros((50, 20)), state, {}, x, dict(left={"held_rows": 0}))
            np.testing.assert_array_equal(y, x)
            self.assertFalse(any(d["applied"]))
