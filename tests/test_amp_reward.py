import unittest

import jax.numpy as jnp
import numpy as np

from amp.loss import style_reward


class AMPRewardTest(unittest.TestCase):
    def test_style_reward_is_finite_and_monotonic(self):
        logits = jnp.array([-4.0, 0.0, 4.0])
        reward, metrics = style_reward(logits, weight=0.2)
        self.assertTrue(np.all(np.isfinite(np.asarray(reward))))
        self.assertLess(float(reward[0]), float(reward[-1]))
        self.assertGreater(float(metrics["amp/style_reward_weighted"]), 0.0)
