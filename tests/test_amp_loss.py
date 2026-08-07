import unittest

import jax
import jax.numpy as jnp
import numpy as np

from amp.discriminator import AMPDiscriminatorConfig, init_discriminator
from amp.loss import discriminator_loss


class AMPLossTest(unittest.TestCase):
    def test_loss_label_direction_and_gradient_penalty_are_finite(self):
        model, params = init_discriminator(
            jax.random.PRNGKey(1),
            input_dim=6,
            config=AMPDiscriminatorConfig(hidden_layer_sizes=(8,)),
        )
        expert = jnp.ones((4, 2, 3), dtype=jnp.float32)
        policy = -jnp.ones((4, 2, 3), dtype=jnp.float32)
        loss, metrics = discriminator_loss(
            model.apply,
            params,
            expert,
            policy,
            gradient_penalty_weight=1.0,
            weight_decay=0.0,
        )
        self.assertTrue(np.isfinite(float(loss)))
        self.assertGreaterEqual(float(metrics["amp/gradient_penalty"]), 0.0)
        self.assertIn("amp/expert_accuracy", metrics)
