"""Exercise pooled-frame statistics independently of the physical dataset."""

import unittest

import numpy as np

from tools.generate_pooled_global_stats import pooled_fields


class PooledGlobalStatsTests(unittest.TestCase):
    def test_frames_weighted_equally_not_episode_extrema(self):
        values = pooled_fields(
            [
                np.zeros((99, 1), dtype=np.float32),
                np.full((1, 1), 100, dtype=np.float32),
            ],
            steps=2,
        )
        self.assertEqual(values["global_q01"], [0.0])
        self.assertAlmostEqual(values["global_q99"][0], 1.0)
        self.assertEqual(values["stepwise_q99"], [values["global_q99"]] * 2)
        self.assertEqual(values["global_max"], [100.0])

    def test_nonfinite_frames_rejected(self):
        with self.assertRaises(ValueError):
            pooled_fields([np.array([[np.nan]], dtype=np.float32)], steps=1)


if __name__ == "__main__":
    unittest.main()
