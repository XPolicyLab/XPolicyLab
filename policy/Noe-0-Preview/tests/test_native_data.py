import unittest

import torch

from noe_robotwin.native16_data import RobotwinEEF16


class NativeDataTests(unittest.TestCase):
    def test_eef16_row_conversion(self):
        row = {
            "video": torch.zeros(3, 9, 384, 320),
            "action": torch.zeros(32, 16),
            "action_valid_mask": torch.ones(32, 16, dtype=torch.bool),
            "action_is_pad": torch.tensor([False] * 31 + [True]),
            "proprio": torch.zeros(1, 16),
            "state_mask": torch.ones(1, 16, dtype=torch.bool),
            "image_is_pad": torch.tensor([False] * 5 + [True] * 4),
            "prompt": "test",
        }
        converted = RobotwinEEF16([row])[0]
        self.assertEqual(tuple(converted["rgb"].shape), (3, 9, 384, 320))
        self.assertTrue(converted["action_valid"][:31].all())
        self.assertFalse(converted["action_valid"][31].any())
        torch.testing.assert_close(
            converted["video_valid"], torch.tensor([True, True, False])
        )


if __name__ == "__main__":
    unittest.main()
