import unittest

import jax.numpy as jnp
import numpy as np

from motion.dataset import load_processed_dataset
from motion.features import extract_motion_features, extract_policy_motion_features


class DictState(dict):
    pass


class MotionFeatureParityTest(unittest.TestCase):
    def test_motion_and_policy_extractors_share_layout(self):
        dataset = load_processed_dataset("artifacts/motion/cmu_walk_amp_initial_v1/processed_dataset.npz")
        qpos = jnp.asarray(dataset.qpos[0, 0])
        qvel = jnp.asarray(dataset.qvel[0, 0])
        motion_features = extract_motion_features(
            {"features": dataset.features[0, 0]},
            dataset.feature_layout,
        )
        policy_features = extract_policy_motion_features(
            {"qpos": qpos, "qvel": qvel},
            dataset.feature_layout,
        )
        self.assertEqual(motion_features.shape, policy_features.shape)
        self.assertTrue(np.all(np.isfinite(np.asarray(policy_features))))
