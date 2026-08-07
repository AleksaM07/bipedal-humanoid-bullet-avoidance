import unittest

import jax.numpy as jnp

from goal_locomotion import joystick_goal_adapter


class JoystickGoalAdapterTest(unittest.TestCase):
    def test_zero_joystick_targets_current_position(self):
        root = jnp.array([[1.0, 2.0], [0.0, 0.0]])
        yaw = jnp.array([0.0, 0.0])
        joystick = jnp.array([[0.0, 0.0], [1.0, 0.0]])
        target, _ = joystick_goal_adapter(joystick, root, yaw)
        self.assertTrue(jnp.allclose(target[0], root[0]))
        self.assertGreater(float(target[1, 0]), 0.0)
