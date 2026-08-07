import unittest

import jax.numpy as jnp

from curriculum import standing_success


class ZeroCommandStandingTest(unittest.TestCase):
    def test_standing_success_requires_low_speed_and_style(self):
        success = standing_success(
            jnp.array([0.05, 0.3]),
            jnp.array([0.02, 0.02]),
            jnp.array([0.9, 0.9]),
            jnp.array([1.0, 1.0]),
            jnp.array([0.1, 0.1]),
        )
        self.assertTrue(bool(success[0]))
        self.assertFalse(bool(success[1]))
