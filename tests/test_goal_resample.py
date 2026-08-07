import unittest

import jax
import jax.numpy as jnp

from goal_locomotion import DWELL, GoalConfig, init_goal_state, update_goal_state


class GoalResampleTest(unittest.TestCase):
    def test_success_resamples_without_reset_counter(self):
        root = jnp.zeros((1, 2))
        yaw = jnp.zeros((1,))
        cfg = GoalConfig(dwell_steps=1, min_distance=0.1, max_distance=0.1)
        state = init_goal_state(jax.random.PRNGKey(0), root, yaw, jnp.array([0]), cfg)
        state.phase = jnp.array([DWELL])
        new_state, _ = update_goal_state(jax.random.PRNGKey(1), state, root, yaw, jnp.array([0.0]), jnp.array([0]), cfg)
        self.assertEqual(int(new_state.connected_goals_count[0]), 1)
