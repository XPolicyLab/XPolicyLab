import unittest

from noe_robotwin.inference import DEFAULT_PROMPT


class PromptContractTests(unittest.TestCase):
    def test_video_instruction_prompt(self):
        self.assertEqual(
            DEFAULT_PROMPT.format(task="Pick up the bottle."),
            "A video recorded from a robot's point of view executing the following instruction: Pick up the bottle.",
        )


if __name__ == "__main__":
    unittest.main()
