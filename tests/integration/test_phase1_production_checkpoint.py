import os
import tempfile
import unittest
from pathlib import Path

import jax

from amp.production import (
    ProductionAMPConfig,
    create_production_state,
    load_production_checkpoint,
    production_amp_update,
    save_production_checkpoint,
)
from amp.types import AMPConfig
from config import EnvConfig
from motion.dataset import load_processed_dataset
from train import make_environment, wrap_biomechanics_training


RUN_INTEGRATION = os.environ.get("PHASE1_RUN_INTEGRATION") == "1"
V16_XML = "generated_models/human_male_180cm_75kg_standard_trainfast_v16.xml"


@unittest.skipUnless(RUN_INTEGRATION, "set PHASE1_RUN_INTEGRATION=1")
class ProductionCheckpointIntegrationTest(unittest.TestCase):
    def test_save_load_continue_restores_full_state(self):
        env = make_environment(
            EnvConfig(
                xml_path=V16_XML,
                training_mode="phase1_amp_ppo",
            ),
            enable_erfi=False,
        )
        wrapped = wrap_biomechanics_training(env, episode_length=10)
        dataset = load_processed_dataset(
            "artifacts/motion/cmu_walk_amp_initial_v1/processed_dataset.npz"
        )
        amp = AMPConfig(
            expert_batch_size=4,
            policy_batch_size=4,
            replay_capacity=32,
        )
        config = ProductionAMPConfig(
            amp=amp,
            rollout_length=2,
            ppo_learning_rate=3e-4,
            entropy_cost=1e-4,
            discounting=0.97,
            gae_lambda=0.95,
            clipping_epsilon=0.2,
            vf_loss_coefficient=0.5,
            reward_scaling=1.0,
            max_grad_norm=1.0,
            ppo_epochs=1,
        )
        networks, optimizer, wrapped, state = create_production_state(
            jax.random.PRNGKey(0),
            env=env,
            wrapped_env=wrapped,
            num_envs=2,
            dataset=dataset,
            config=config,
            network_config={
                "policy_hidden_layer_sizes": (32, 32),
                "value_hidden_layer_sizes": (32, 32),
                "policy_obs_key": "state",
                "value_obs_key": "privileged_state",
            },
        )
        state, metrics = production_amp_update(
            wrapped_env=wrapped,
            ppo_networks=networks,
            ppo_optimizer=optimizer,
            state=state,
            dataset=dataset,
            config=config,
        )
        self.assertGreater(metrics["reward/style_mean"], 0.0)
        self.assertGreater(metrics["ppo/policy_param_delta"], 0.0)
        self.assertGreater(metrics["ppo/value_param_delta"], 0.0)
        self.assertGreater(metrics["amp/discriminator_param_delta"], 0.0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint"
            metadata = {
                "motion_manifest_hash": "motion",
                "feature_config_hash": "feature",
                "xml_hash": "xml",
                "resolved_config_hash": "config",
            }
            save_production_checkpoint(path, state, metadata)
            restored, loaded = load_production_checkpoint(path, template=state)
            self.assertEqual(restored.update_step, state.update_step)
            self.assertEqual(
                int(restored.amp_state.replay_buffer.size),
                int(state.amp_state.replay_buffer.size),
            )
            self.assertEqual(loaded["resolved_config_hash"], "config")
            continued, _ = production_amp_update(
                wrapped_env=wrapped,
                ppo_networks=networks,
                ppo_optimizer=optimizer,
                state=restored,
                dataset=dataset,
                config=config,
            )
            self.assertEqual(continued.update_step, state.update_step + 1)


if __name__ == "__main__":
    unittest.main()
