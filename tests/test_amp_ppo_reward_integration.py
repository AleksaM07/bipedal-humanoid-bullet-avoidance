import unittest

from amp.live_ppo import run_live_amp_ppo_smoke


class AMPPPORewardIntegrationTest(unittest.TestCase):
    def test_amp_reward_enters_live_ppo_reward(self):
        result = run_live_amp_ppo_smoke("artifacts/test_amp_live_reward", updates=1)
        metrics = result["history"][-1]
        self.assertGreater(metrics["amp/live_reward_weighted"], 0.0)
        self.assertGreater(metrics["reward/final_total"], metrics["reward/pre_override_total"] - 1e-6)
        self.assertGreater(metrics["ppo/policy_param_delta"], 0.0)
        self.assertGreater(metrics["amp/discriminator_param_delta"], 0.0)
