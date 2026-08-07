import unittest

import jax
import jax.numpy as jnp

from goal_locomotion import sample_targets


class GoalTargetSamplerTest(unittest.TestCase):
    def test_targets_can_be_front_lateral_and_behind(self):
        root = jnp.zeros((3, 2))
        yaw = jnp.zeros((3,))
        targets, _ = sample_targets(jax.random.PRNGKey(0), root, yaw, jnp.array([0, 2, 4]))
        self.assertEqual(targets.shape, (3, 2))
        self.assertGreater(float(targets[0, 0]), 0.0)
        self.assertLess(float(targets[2, 0]), 0.0)
