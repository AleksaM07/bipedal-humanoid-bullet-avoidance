import tempfile
import unittest
from pathlib import Path

import jax.numpy as jnp
from brax.training.acme import running_statistics
from flax import serialization

from amp.production import restore_jax_pytree


class ProductionCheckpointArrayTest(unittest.TestCase):
    def test_running_normalizer_restores_as_jax_arrays(self):
        sample = {"state": jnp.zeros((3,)), "privileged_state": jnp.zeros((5,))}
        normalizer = running_statistics.init_state(sample, std_eps=1e-3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "normalizer.msgpack"
            path.write_bytes(serialization.to_bytes(normalizer))
            restored = restore_jax_pytree(path, normalizer)
        self.assertIsInstance(restored.mean["state"], jnp.ndarray)
        updated = running_statistics.update(
            restored,
            {
                "state": jnp.zeros((2, 3)),
                "privileged_state": jnp.zeros((2, 5)),
            },
        )
        self.assertEqual(updated.mean["state"].shape, (3,))


if __name__ == "__main__":
    unittest.main()
