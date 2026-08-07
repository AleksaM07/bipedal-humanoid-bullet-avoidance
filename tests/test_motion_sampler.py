import unittest

import jax
import jax.numpy as jnp
import numpy as np

from motion.sampler import clip_probabilities, sample_motion_windows


class MotionSamplerTest(unittest.TestCase):
    def test_static_shape_and_reproducible_seed(self):
        features = jnp.arange(3 * 10 * 4, dtype=jnp.float32).reshape(3, 10, 4)
        mask = jnp.ones((3, 10), dtype=bool)
        frame_counts = jnp.array([10, 8, 6], dtype=jnp.int32)
        key = jax.random.PRNGKey(7)
        first, clip_a, mask_a = sample_motion_windows(
            key,
            features,
            mask,
            frame_counts,
            batch_size=5,
            window_length=2,
        )
        second, clip_b, mask_b = sample_motion_windows(
            key,
            features,
            mask,
            frame_counts,
            batch_size=5,
            window_length=2,
        )
        self.assertEqual(first.shape, (5, 2, 4))
        self.assertTrue(np.array_equal(np.asarray(first), np.asarray(second)))
        self.assertTrue(np.array_equal(np.asarray(clip_a), np.asarray(clip_b)))
        self.assertTrue(np.array_equal(np.asarray(mask_a), np.asarray(mask_b)))

    def test_sampling_distribution(self):
        frame_counts = jnp.array([10, 20], dtype=jnp.int32)
        uniform = clip_probabilities(frame_counts, distribution="uniform_by_clip")
        by_frame = clip_probabilities(frame_counts, distribution="uniform_by_frame")
        self.assertTrue(np.allclose(np.asarray(uniform), [0.5, 0.5]))
        self.assertTrue(np.allclose(np.asarray(by_frame), [1 / 3, 2 / 3]))
