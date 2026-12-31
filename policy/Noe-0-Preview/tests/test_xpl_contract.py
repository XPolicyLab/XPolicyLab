import unittest

import numpy as np

from noe_robotwin.contracts import wxyz_to_xyzw, xyzw_to_wxyz


class XPolicyContractTests(unittest.TestCase):
    def test_quaternion_roundtrip(self):
        xpl = np.array(
            [1, 2, 3, 1, 0, 0, 0, 0.1, 4, 5, 6, 0.5, 0.5, 0.5, 0.5, 0.2], np.float32
        )
        model = wxyz_to_xyzw(xpl)
        np.testing.assert_array_equal(model[3:7], [0, 0, 0, 1])
        np.testing.assert_array_equal(xyzw_to_wxyz(model), xpl)


if __name__ == "__main__":
    unittest.main()
