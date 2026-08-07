import unittest

import jax
import jax.numpy as jnp

from amp.live_ppo import LiveAMPConfig, create_live_state, rollout_policy
from amp.types import AMPConfig
from config import EnvConfig
from motion.dataset import load_processed_dataset
from train import make_environment


class AMPLiveRolloutFeaturesTest(unittest.TestCase):
    def test_policy_windows_from_real_env_rollout(self):
        env = make_environment(EnvConfig(xml_path="generated_models/human_male_180cm_75kg_standard_trainfast_v16.xml"))
        dataset = load_processed_dataset("artifacts/motion/cmu_walk_amp_initial_v1/processed_dataset.npz")
        config = LiveAMPConfig(amp=AMPConfig(policy_batch_size=2, expert_batch_size=2), rollout_length=2)
        networks, _, normalizer, env_state, state = create_live_state(jax.random.PRNGKey(0), env, dataset, config)
        _, _, windows, _ = rollout_policy(
            env,
            networks,
            state.ppo_params,
            env_state,
            jax.random.PRNGKey(1),
            dataset.feature_layout,
            normalizer,
            config,
        )
        self.assertEqual(windows.shape, (1, 2, 2, dataset.features.shape[-1]))
        self.assertTrue(jnp.all(jnp.isfinite(windows)))
