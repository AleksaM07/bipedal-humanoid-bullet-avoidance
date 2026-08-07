import unittest

import jax.numpy as jnp
import numpy as np

from amp.normalizer import init_normalizer, normalize, update_normalizer


class AMPNormalizerTest(unittest.TestCase):
    def test_update_and_normalize_finite(self):
        state = init_normalizer(3)
        batch = jnp.array([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])
        state = update_normalizer(state, batch)
        normalized = normalize(state, batch)
        self.assertTrue(np.all(np.isfinite(np.asarray(normalized))))
        self.assertGreater(float(state.count), 2.0)
