import json
import unittest
from pathlib import Path


class Phase1ScenarioManifestTest(unittest.TestCase):
    def test_required_categories_and_deterministic_fields(self):
        payload = json.loads(
            Path("evaluation/scenarios/phase1_goal_v1.json").read_text(
                encoding="utf-8"
            )
        )
        required = {
            "short_front",
            "long_front",
            "lateral",
            "behind",
            "large_turn",
            "stop_and_orient",
            "connected_targets",
        }
        categories = {row["category"] for row in payload["scenarios"]}
        self.assertEqual(categories, required)
        for row in payload["scenarios"]:
            for key in (
                "scenario_id",
                "seed",
                "initial_position",
                "initial_yaw",
                "target_position",
                "target_final_yaw",
                "time_limit",
                "category",
            ):
                self.assertIn(key, row)
        behind = next(row for row in payload["scenarios"] if row["category"] == "behind")
        self.assertLess(behind["target_position"][0], 0.0)


if __name__ == "__main__":
    unittest.main()
