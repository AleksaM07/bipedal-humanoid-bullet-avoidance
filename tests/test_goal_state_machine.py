import unittest

import jax
import jax.numpy as jnp

from goal_locomotion import BRAKE, GoalConfig, init_goal_state, update_goal_state


class GoalStateMachineTest(unittest.TestCase):
    def test_approach_to_brake(self):
        root = jnp.zeros((1, 2))
        yaw = jnp.zeros((1,))
        state = init_goal_state(jax.random.PRNGKey(0), root, yaw, jnp.array([0]), GoalConfig(max_distance=0.6, min_distance=0.6))
        new_state, _ = update_goal_state(jax.random.PRNGKey(1), state, root, yaw, jnp.array([1.0]), jnp.array([0]))
        self.assertEqual(int(new_state.phase[0]), BRAKE)
