import unittest

import jax
import jax.numpy as jnp

from amp.trainer import make_policy_like_windows
from motion.dataset import load_processed_dataset
from motion.sampler import sample_motion_windows


class AMPBatchShapesTest(unittest.TestCase):
    def test_expert_and_policy_batch_shapes_match(self):
        dataset = load_processed_dataset("artifacts/motion/cmu_walk_amp_initial_v1/processed_dataset.npz")
        expert, _, _ = sample_motion_windows(
            jax.random.PRNGKey(0),
            jnp.asarray(dataset.features),
            jnp.asarray(dataset.valid_frame_mask),
            jnp.asarray(dataset.frame_counts),
            batch_size=8,
            window_length=2,
        )
        policy = make_policy_like_windows(expert)
        self.assertEqual(expert.shape, policy.shape)
        self.assertEqual(expert.shape[-1], dataset.features.shape[-1])
