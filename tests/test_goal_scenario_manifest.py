import json
import unittest


class GoalScenarioManifestTest(unittest.TestCase):
    def test_manifest_categories_exist(self):
        with open("evaluation/scenarios/phase1_goal_v1.json", encoding="utf-8") as file:
            data = json.load(file)
        categories = {row["category"] for row in data["scenarios"]}
        self.assertIn("short_front", categories)
        self.assertIn("connected_targets", categories)
