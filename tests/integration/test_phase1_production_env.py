import os
import unittest

import jax
import jax.numpy as jnp

from config import EnvConfig
from curriculum import command_for_level
from goal_locomotion import DWELL
from train import make_environment


RUN_INTEGRATION = os.environ.get("PHASE1_RUN_INTEGRATION") == "1"
V16_XML = "generated_models/human_male_180cm_75kg_standard_trainfast_v16.xml"


@unittest.skipUnless(RUN_INTEGRATION, "set PHASE1_RUN_INTEGRATION=1")
class Phase1ProductionEnvIntegrationTest(unittest.TestCase):
    def test_real_vectorized_commands_and_promotion(self):
        env = make_environment(
            EnvConfig(
                xml_path=V16_XML,
                training_mode="phase1_amp_curriculum",
                curriculum_enabled=True,
            ),
            enable_erfi=False,
        )
        keys = jax.random.split(jax.random.PRNGKey(0), 2)
        state = jax.vmap(env.reset)(keys)
        levels = jnp.array([0, 2], dtype=jnp.int32)
        commands = command_for_level(jax.random.PRNGKey(1), levels)
        state.info["curriculum_level"] = levels
        state.info["command"] = commands
        observations = jax.vmap(env._get_obs)(state.data, state.info)
        self.assertEqual(float(observations["state"][0, 9]), 0.0)
        self.assertGreater(float(observations["state"][1, 9]), 0.0)

        single = jax.tree_util.tree_map(lambda value: value[0], state)
        single.info["curriculum_success_ema"] = jnp.array(0.9)
        single.info["curriculum_episodes_at_level"] = jnp.array(3)
        single.info["command_hold_counter"] = jnp.array(199)
        single.info["last_amp_style"] = jnp.array(0.2)
        promoted = jax.jit(env.step)(single, jnp.zeros(env.action_size))
        self.assertEqual(int(promoted.info["curriculum_level"]), 1)
        self.assertGreater(float(promoted.info["command"][0]), 0.0)

    def test_goal_observation_dwell_and_connected_resample(self):
        env = make_environment(
            EnvConfig(
                xml_path=V16_XML,
                training_mode="phase1_amp_goal",
                curriculum_enabled=True,
                goal_conditioned=True,
            ),
            enable_erfi=False,
        )
        state = env.reset(jax.random.PRNGKey(10))
        info = dict(state.info)
        info["target_position"] = state.data.qpos[:2]
        info["target_final_yaw"] = env._root_yaw(state.data)
        info["goal_phase"] = jnp.array(DWELL, dtype=jnp.int32)
        info["dwell_counter"] = jnp.array(env._goal_config.dwell_steps - 1)
        info["previous_target_distance"] = jnp.array(0.0)
        state = state.replace(info=info, obs=env._get_obs(state.data, info))
        goal_slice = state.obs["state"][9:14]
        self.assertEqual(goal_slice.shape, (5,))
        old_qpos = state.data.qpos
        result = jax.jit(env.step)(state, jnp.zeros(env.action_size))
        self.assertEqual(int(result.info["connected_goals_count"]), 1)
        self.assertFalse(bool(result.done))
        self.assertLess(float(jnp.linalg.norm(result.data.qpos - old_qpos)), 0.2)
        self.assertEqual(float(result.metrics["reward/goal_progress"]), 0.0)
        self.assertEqual(float(result.metrics["reward/success_bonus"]), 1.0)
        self.assertEqual(env._goal_config.dwell_steps, 75)


if __name__ == "__main__":
    unittest.main()
