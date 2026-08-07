import jax.numpy as jnp
import numpy as np
import unittest
from brax.training.agents.ppo import losses


class TimeoutBootstrapTest(unittest.TestCase):
    def test_terminal_and_timeout_targets_differ_numerically(self):
        rewards = jnp.array([[1.0], [1.0]])
        values = jnp.array([[0.5], [5.0]])
        bootstrap_value = jnp.array([10.0])
        discount = 0.9

        terminal_vs, _ = losses.compute_gae(
            truncation=jnp.array([[0.0], [0.0]]),
            termination=jnp.array([[0.0], [1.0]]),
            rewards=rewards,
            values=values,
            bootstrap_value=bootstrap_value,
            lambda_=1.0,
            discount=discount,
        )
        timeout_bootstrap_vs, _ = losses.compute_gae(
            truncation=jnp.array([[0.0], [1.0]]),
            termination=jnp.array([[0.0], [0.0]]),
            rewards=rewards,
            values=values,
            bootstrap_value=bootstrap_value,
            lambda_=1.0,
            discount=discount,
        )

        self.assertTrue(np.isclose(float(terminal_vs[0, 0]), 1.9))
        self.assertTrue(np.isclose(float(timeout_bootstrap_vs[0, 0]), 5.5))
        self.assertTrue(np.isclose(float(timeout_bootstrap_vs[1, 0]), 5.0))
        self.assertGreater(float(timeout_bootstrap_vs[0, 0]), float(terminal_vs[0, 0]))

    def test_brax_truncation_mask_behavior_is_pinned(self):
        rewards = jnp.array([[1.0]])
        values = jnp.array([[0.5]])
        bootstrap_value = jnp.array([10.0])

        truncated_vs, advantages = losses.compute_gae(
            truncation=jnp.array([[1.0]]),
            termination=jnp.array([[0.0]]),
            rewards=rewards,
            values=values,
            bootstrap_value=bootstrap_value,
            lambda_=1.0,
            discount=0.9,
        )

        self.assertTrue(np.isclose(float(truncated_vs[0, 0]), 0.5))
        self.assertTrue(np.isclose(float(advantages[0, 0]), 0.0))
