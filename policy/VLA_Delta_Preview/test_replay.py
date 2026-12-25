"""CPU regression checks for independent sampling."""
import unittest
import torch

if __package__:
    from .sampling import ActionNoise
else:
    from sampling import ActionNoise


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


if __name__ == "__main__":
    unittest.main()
