import unittest

import jax.numpy as jnp

from goal_locomotion import GoalState, goal_observation


class GoalObservationFrameTest(unittest.TestCase):
    def test_global_translation_invariant(self):
        root = jnp.array([[1.0, 2.0]])
        yaw = jnp.array([0.5])
        state = GoalState(
            target_xy=jnp.array([[2.0, 2.5]]),
            final_yaw=yaw,
            phase=jnp.array([0]),
            dwell_counter=jnp.array([0]),
            previous_distance=jnp.array([1.0]),
            connected_goals_count=jnp.array([0]),
        )
        obs_a = goal_observation(state, root, yaw)
        shifted_state = GoalState(
            target_xy=state.target_xy + 10.0,
            final_yaw=yaw,
            phase=state.phase,
            dwell_counter=state.dwell_counter,
            previous_distance=state.previous_distance,
            connected_goals_count=state.connected_goals_count,
        )
        obs_b = goal_observation(shifted_state, root + 10.0, yaw)
        self.assertTrue(jnp.allclose(obs_a, obs_b))
