import unittest

from config import EnvConfig, TrainConfig
from train import validate_training_mode


class Phase1TrainingModeTest(unittest.TestCase):
    def test_amp_label_cannot_enter_legacy_path(self):
        env = EnvConfig(training_mode="phase1_amp_ppo")
        train = TrainConfig(training_mode="phase1_amp_ppo", amp_enabled=False)
        with self.assertRaisesRegex(ValueError, "AMP-labelled"):
            validate_training_mode(env, train)

    def test_goal_mode_requires_goal_env(self):
        env = EnvConfig(training_mode="phase1_amp_goal")
        train = TrainConfig(
            training_mode="phase1_amp_goal",
            amp_enabled=True,
            curriculum_enabled=True,
            goal_conditioned=True,
        )
        with self.assertRaisesRegex(ValueError, "goal-conditioned"):
            validate_training_mode(env, train)


if __name__ == "__main__":
    unittest.main()
