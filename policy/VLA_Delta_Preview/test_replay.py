"""CPU regression checks for independent sampling and unified action postprocessing."""
import unittest
import numpy as np
import torch

if __package__:
    from .sampling import ActionNoise
    from .unified_action_postprocessing import UnifiedActionPostprocessor
else:
    from sampling import ActionNoise
    from unified_action_postprocessing import UnifiedActionPostprocessor


class ReplayTests(unittest.TestCase):
    def test_noise(self):
        def draw(streams, keys, seed=7):
            mode = ActionNoise(streams, keys, seed, (30, 60))
            with mode:
                value = torch.randn_like(torch.zeros(len(keys), 30, 60))
            self.assertEqual(mode.draws, 1)
            return value

        stream = {}
        first = draw(stream, [3, 8])
        second = draw(stream, [8])
        reordered = draw(stream, [8, 3])
        self.assertTrue(torch.equal(second[0], reordered[1]))
        self.assertTrue(torch.equal(first[1], draw({}, [0])[0]))
        self.assertFalse(torch.equal(first[1], second[0]))
        self.assertFalse(torch.equal(first[1], draw({}, [0], 8)[0]))

    def test_stall(self):
        postprocessor = UnifiedActionPostprocessor()
        def apply(z, target, requested, env=0):
            state, cmd = {}, {}
            for arm in ("left", "right"):
                state[arm + "_ee_pose"] = [0, 0, z, 1, 0, 0, 0]
                cmd[arm + "_ee_pose"] = [0, 0, requested, 1, 0, 0, 0]
                cmd[arm + "_ee_joint_state"] = np.array([target])
            result = postprocessor.apply(cmd, state, env)
            self.assertAlmostEqual(cmd["left_ee_joint_state"][0], target)
            return result["left_ee_joint_state"][0]
        for target in (.48, .42, .38):
            apply(.1, target, .1)
        self.assertEqual(apply(.11, .38, .10), 0.)
        self.assertEqual(apply(.11, .38, .10, env=1), .38)
        self.assertEqual(apply(.11, .38, .10), 0.)
        self.assertEqual(apply(.11, .38, .10), 0.)
        self.assertEqual(apply(.11, .38, .10), .38)


if __name__ == "__main__":
    unittest.main()
