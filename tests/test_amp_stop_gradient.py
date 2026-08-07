import unittest

import jax
import jax.numpy as jnp

from amp.loss import style_reward


class AMPStopGradientTest(unittest.TestCase):
    def test_style_reward_can_be_stopped_for_ppo(self):
        logits = jnp.array([0.1, 0.2])

        def objective(x):
            reward, _ = style_reward(jax.lax.stop_gradient(x), weight=0.2)
            return jnp.sum(reward)

        grad = jax.grad(objective)(logits)
        self.assertTrue(jnp.all(grad == 0.0))
