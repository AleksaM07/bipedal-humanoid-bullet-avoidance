import jax
import jax.numpy as jnp
import unittest

from biomechanics_env import BiomechanicsJoystickEnv
from phase1_termination import TERMINATION_REASON, termination_reason_name


V16_XML = "generated_models/human_male_180cm_75kg_standard_trainfast_v16.xml"


class TerminationSemanticsTest(unittest.TestCase):
    def test_env_exposes_termination_fields_on_reset_and_step(self):
        env = BiomechanicsJoystickEnv(
            config_overrides={
                "xml_path": V16_XML,
                "enable_erfi": False,
                "reference_gait": "none",
            }
        )
        state = env.reset(jax.random.PRNGKey(0))
        self.assertIn("terminated", state.info)
        self.assertIn("truncated", state.info)
        self.assertIn("termination_reason", state.info)
        self.assertEqual(int(state.info["termination_reason"]), TERMINATION_REASON.NONE)

        next_state = env.step(state, jnp.zeros(env.action_size))
        self.assertIn("terminated", next_state.info)
        self.assertIn("truncated", next_state.info)
        self.assertIn("termination_reason", next_state.info)
        self.assertEqual(termination_reason_name(TERMINATION_REASON.TIMEOUT), "timeout")
