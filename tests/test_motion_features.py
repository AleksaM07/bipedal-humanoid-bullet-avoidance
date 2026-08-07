import unittest

import jax.numpy as jnp
import numpy as np

from motion.features import build_feature_layout, extract_motion_features, extract_policy_motion_features


class DummyPipelineState:
    def __init__(self):
        self.qpos = jnp.arange(25, dtype=jnp.float32)
        self.qvel = jnp.arange(24, dtype=jnp.float32)


class DummyEnvState:
    def __init__(self):
        self.pipeline_state = DummyPipelineState()


class MotionFeaturesTest(unittest.TestCase):
    def test_motion_and_policy_feature_shape_match(self):
        config = {
            "schema_version": 1,
            "feature_config_id": "test",
            "groups": {
                "root_height": {"enabled": True},
                "root_linear_velocity": {"enabled": True},
                "root_angular_velocity": {"enabled": True},
                "joint_positions": {"enabled": True, "joints": ["a", "b"]},
                "joint_velocities": {"enabled": True, "joints": ["a", "b"]},
            },
        }
        layout = build_feature_layout(config)
        motion_features = extract_motion_features(
            {"features": np.zeros((3, layout["feature_dim"]), dtype=np.float32)},
            layout,
        )
        policy_features = extract_policy_motion_features(DummyEnvState(), layout)
        self.assertEqual(motion_features.shape[-1], policy_features.shape[-1])
