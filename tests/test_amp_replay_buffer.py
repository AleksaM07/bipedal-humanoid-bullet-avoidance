import unittest

import jax
import jax.numpy as jnp

from amp.replay_buffer import create_replay_buffer, insert_batch, sample_batch


class AMPReplayBufferTest(unittest.TestCase):
    def test_insert_sample_static_shape(self):
        state = create_replay_buffer(8, 2, 3)
        batch = jnp.ones((5, 2, 3), dtype=jnp.float32)
        state = insert_batch(state, batch)
        sample = sample_batch(state, jax.random.PRNGKey(0), 4)
        self.assertEqual(sample.shape, (4, 2, 3))
        self.assertEqual(int(state.size), 5)
