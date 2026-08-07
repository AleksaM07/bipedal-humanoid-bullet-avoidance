import unittest

import jax
import jax.numpy as jnp
import numpy as np

from amp.discriminator import AMPDiscriminatorConfig, init_discriminator


class AMPDiscriminatorTest(unittest.TestCase):
    def test_forward_shape_and_finite_logits(self):
        model, params = init_discriminator(
            jax.random.PRNGKey(0),
            input_dim=38,
            config=AMPDiscriminatorConfig(hidden_layer_sizes=(32, 16)),
        )
        logits = model.apply(params, jnp.ones((5, 38), dtype=jnp.float32))
        self.assertEqual(logits.shape, (5,))
        self.assertTrue(np.all(np.isfinite(np.asarray(logits))))
