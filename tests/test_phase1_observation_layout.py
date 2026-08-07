import json
import unittest
from pathlib import Path


class Phase1ObservationLayoutTest(unittest.TestCase):
    def test_actor_goal_layout_has_no_global_xy_or_phase(self):
        layout = json.loads(
            Path("configs/phase1/observation_layout_v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(layout["goal_actor_slice"], [9, 14])
        self.assertFalse(layout["actor_phase_exposed"])
        self.assertNotIn("global_target_xy", layout["goal_actor_fields"])
        self.assertIn("global_target_xy", layout["critic_only_goal_fields"])


if __name__ == "__main__":
    unittest.main()
