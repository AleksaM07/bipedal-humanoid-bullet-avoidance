import jax
import jax.numpy as jnp
import numpy as np
import unittest

from biomechanics_env import BiomechanicsJoystickEnv


V16_XML = "generated_models/human_male_180cm_75kg_standard_trainfast_v16.xml"


class RewardDecompositionTest(unittest.TestCase):
    def test_reward_components_reconstruct_pre_override_total(self):
        env = BiomechanicsJoystickEnv(
            config_overrides={
                "xml_path": V16_XML,
                "enable_erfi": False,
                "reference_gait": "none",
            }
        )
        state = env.reset(jax.random.PRNGKey(0))
        action = jnp.zeros(env.action_size)
        next_data = env.step_with_joint_torque_injection(
            state.data,
            env._default_ctrl,
            jax.random.PRNGKey(1),
            state.info["episode_torque_offset"],
            state.info["use_rfi"],
        )
        breakdown = env._get_reward_breakdown(
            next_data,
            action,
            state.info["last_action"],
            state.info,
        )
        component_sum = sum(
            value for key, value in breakdown.items() if key.startswith("component/")
        )

        self.assertTrue(
            np.isclose(
                float(component_sum),
                float(breakdown["pre_override_total"]),
                atol=1e-5,
            )
        )
        self.assertIn("group/termination", breakdown)
        self.assertIn("termination/terminal_override", breakdown)
