import unittest

from tools.aggregate_phase1_results import aggregate_payloads


class Phase1ResultAggregationTest(unittest.TestCase):
    def test_aggregates_seeds_and_warns_about_mixed_budgets(self):
        payloads = [
            {
                "experiment_id": "goal",
                "budget_class": budget,
                "seed": seed,
                "scenarios": [
                    {
                        "category": "behind",
                        "goal_success": success,
                        "connected_goals": int(success),
                    }
                ],
                "speed_sweep": [],
            }
            for budget, seed, success in (
                ("50m", 7, True),
                ("50m", 17, False),
                ("20m", 27, True),
            )
        ]
        result = aggregate_payloads(payloads)
        self.assertTrue(result["warnings"])
        self.assertEqual(len(result["groups"]), 2)
        self.assertEqual(result["groups"]["goal::50m"]["seed_count"], 2)


if __name__ == "__main__":
    unittest.main()
