import unittest

import jax
import jax.numpy as jnp

from curriculum import FAST_FORWARD, SLOW_FORWARD, command_for_level


class CommandResamplingTest(unittest.TestCase):
    def test_speed_ranges_are_level_specific(self):
        command = command_for_level(jax.random.PRNGKey(1), jnp.array([SLOW_FORWARD, FAST_FORWARD]))
        self.assertGreaterEqual(float(command[0, 0]), 0.3)
        self.assertLessEqual(float(command[0, 0]), 0.6)
        self.assertGreaterEqual(float(command[1, 0]), 0.6)
        self.assertLessEqual(float(command[1, 0]), 1.0)
