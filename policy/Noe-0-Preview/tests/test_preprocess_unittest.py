import unittest

import numpy as np
import torch

from noe_robotwin.preprocess import build_canvas


class PreprocessTests(unittest.TestCase):
    def test_three_view_canvas_and_order(self):
        images = {
            "head_camera": np.full((240, 320, 3), 53, np.uint8),
            "left_camera": np.full((240, 320, 3), 137, np.uint8),
            "right_camera": np.full((240, 320, 3), 214, np.uint8),
        }
        canvas = build_canvas(images)
        self.assertEqual(tuple(canvas.shape), (1, 3, 384, 320))
        torch.testing.assert_close(
            canvas[:, :, :256], torch.full((1, 3, 256, 320), 53 / 127.5 - 1)
        )
        torch.testing.assert_close(
            canvas[:, :, 256:, :160], torch.full((1, 3, 128, 160), 137 / 127.5 - 1)
        )
        torch.testing.assert_close(
            canvas[:, :, 256:, 160:], torch.full((1, 3, 128, 160), 214 / 127.5 - 1)
        )


if __name__ == "__main__":
    unittest.main()
