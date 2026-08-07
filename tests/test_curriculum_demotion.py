import unittest

import jax.numpy as jnp

from curriculum import CurriculumConfig, init_curriculum_state, update_curriculum_state


class CurriculumDemotionTest(unittest.TestCase):
    def test_demotion_on_failure(self):
        state = init_curriculum_state(1, start_level=2)
        cfg = CurriculumConfig(ema_alpha=1.0, min_episodes_before_demotion=1)
        state = update_curriculum_state(state, jnp.array([False]), jnp.array([True]), cfg)
        self.assertEqual(int(state.level[0]), 1)
        self.assertEqual(int(state.demotion_count[0]), 1)
