import jax
import unittest

from biomechanics_env import BiomechanicsJoystickEnv
from phase1_termination import TERMINATION_REASON


V16_XML = "generated_models/human_male_180cm_75kg_standard_trainfast_v16.xml"
MOTION_INIT_DATASET = "artifacts/motion/cmu_walk_amp_initial_v1/processed_dataset.npz"


class MotionInitResetTest(unittest.TestCase):
    def test_random_motion_init_never_starts_terminal(self):
        env = BiomechanicsJoystickEnv(
            config_overrides={
                "xml_path": V16_XML,
                "enable_erfi": False,
                "reference_gait": "none",
                "random_motion_init": True,
                "motion_init_dataset": MOTION_INIT_DATASET,
                "motion_init_probability": 1.0,
                "random_heading_init": True,
            }
        )
        reset_fn = jax.jit(env.reset)

        for seed in range(8):
            state = reset_fn(jax.random.PRNGKey(seed))
            jax.block_until_ready(state.done)
            self.assertEqual(
                int(state.info["termination_reason"]),
                TERMINATION_REASON.NONE,
            )


if __name__ == "__main__":
    unittest.main()
