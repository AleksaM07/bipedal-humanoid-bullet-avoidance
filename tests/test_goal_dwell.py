import unittest

import jax
import jax.numpy as jnp

from goal_locomotion import DWELL, GoalConfig, init_goal_state, update_goal_state


class GoalDwellTest(unittest.TestCase):
    def test_dwell_requires_consecutive_valid_steps(self):
        root = jnp.zeros((1, 2))
        yaw = jnp.zeros((1,))
        cfg = GoalConfig(dwell_steps=3, min_distance=0.1, max_distance=0.1)
        state = init_goal_state(jax.random.PRNGKey(0), root, yaw, jnp.array([0]), cfg)
        state.phase = jnp.array([DWELL])
        for _ in range(2):
            state, _ = update_goal_state(jax.random.PRNGKey(1), state, root, yaw, jnp.array([0.0]), jnp.array([0]), cfg)
        self.assertEqual(int(state.dwell_counter[0]), 2)
        state, _ = update_goal_state(jax.random.PRNGKey(2), state, root, yaw, jnp.array([1.0]), jnp.array([0]), cfg)
        self.assertEqual(int(state.dwell_counter[0]), 0)
