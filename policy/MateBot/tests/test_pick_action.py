"""The registered pick reserves its complete segment before submission."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from XPolicyLab.policy.MateBot.frame_action import PICK_STEP_DEFAULTS, run


class PickActionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        env = patch.dict("os.environ", {"MATEBOT_ACTION_INPUT": str(self.root)})
        env.start()
        self.addCleanup(env.stop)
        self.args = {"op": "pick", "pick": json.dumps({"arm": "right", "xyz": [0.2, 0.1, 0.8], "yaw": 0})}

    def set_packet(self, remaining):
        (self.root / "obs.json").write_text(json.dumps({
            "step": 12, "remaining_steps": remaining,
            "state": {"right_ee_joint_state": [1.0]},
        }))

    def test_pick_chains_lower_close_lift_with_one_camera_grounded_pose(self):
        self.set_packet(sum(PICK_STEP_DEFAULTS))
        result = run(self.args)
        graph = json.loads((self.root / "submitted.json").read_text())
        approach, lower, close, lift = graph["nodes"]
        self.assertEqual(result["controls"], sum(PICK_STEP_DEFAULTS))
        self.assertEqual(graph["step"], 12)
        self.assertEqual(approach["mode"], "transit")
        self.assertEqual(lower["mode"], lift["mode"])
        self.assertEqual(lower["yaw"], lift["yaw"])
        self.assertEqual(close["grip"], lift["grip"])
        self.assertGreater(lift["xyz"][2], lower["xyz"][2])

    def test_insufficient_budget_does_not_publish_an_action(self):
        self.set_packet(sum(PICK_STEP_DEFAULTS) - 1)
        with self.assertRaisesRegex(ValueError, "current budget"):
            run(self.args)
        self.assertFalse((self.root / "submitted.json").exists())
