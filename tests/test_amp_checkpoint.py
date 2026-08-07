import tempfile
import unittest

import jax
import jax.numpy as jnp
import optax

from amp.checkpoint import load_amp_checkpoint, save_amp_checkpoint
from amp.trainer import amp_update, create_amp_state
from amp.types import AMPConfig


class AMPCheckpointTest(unittest.TestCase):
    def test_checkpoint_roundtrip(self):
        config = AMPConfig(window_length=2)
        model, optimizer, state = create_amp_state(jax.random.PRNGKey(0), config, input_dim=6)
        with tempfile.TemporaryDirectory() as tmp:
            save_amp_checkpoint(tmp, state, {"xml_hash": "abc", "feature_config_hash": "def"})
            loaded, metadata = load_amp_checkpoint(
                tmp,
                params_template=state.params,
                optimizer_template=state.optimizer_state,
            )
        self.assertEqual(loaded.step, 0)
        self.assertEqual(metadata["xml_hash"], "abc")
        self.assertEqual(int(loaded.replay_buffer.size), 0)
        continued, _ = amp_update(
            jax.random.PRNGKey(1),
            model,
            optimizer,
            loaded,
            jnp.zeros((2, 2, 3), dtype=jnp.float32),
            jnp.ones((2, 2, 3), dtype=jnp.float32) * 0.01,
            config,
        )
        self.assertEqual(continued.step, loaded.step + 1)
