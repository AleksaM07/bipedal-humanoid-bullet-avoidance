import unittest

import jax.numpy as jnp

from curriculum import CurriculumConfig, init_curriculum_state, update_curriculum_state


class CurriculumPromotionTest(unittest.TestCase):
    def test_promotion_after_multiple_successes(self):
        state = init_curriculum_state(1)
        cfg = CurriculumConfig(ema_alpha=1.0, min_episodes_before_promotion=2)
        for _ in range(2):
            state = update_curriculum_state(state, jnp.array([True]), jnp.array([False]), cfg)
        self.assertEqual(int(state.level[0]), 1)
        self.assertEqual(int(state.promotion_count[0]), 1)
