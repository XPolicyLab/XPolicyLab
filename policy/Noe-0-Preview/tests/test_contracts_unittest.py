import unittest

import numpy as np

from noe_robotwin.contracts import validate_action, validate_state


class ContractTests(unittest.TestCase):
    def test_eef16_contract(self):
        self.assertEqual(validate_state(np.zeros(16, dtype=np.float32)).shape, (16,))
        self.assertEqual(
            validate_action(np.zeros((32, 16), dtype=np.float32)).shape, (32, 16)
        )

    def test_invalid_state_contract(self):
        for value in (np.zeros(15), np.zeros((31, 16)), np.full(16, np.nan)):
            with self.assertRaises(ValueError):
                validate_state(value)

    def test_invalid_action_contract(self):
        with self.assertRaises(ValueError):
            validate_action(np.zeros((31, 16)))


if __name__ == "__main__":
    unittest.main()
