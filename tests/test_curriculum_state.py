import unittest

import jax

from curriculum import command_for_level, init_curriculum_state


class CurriculumStateTest(unittest.TestCase):
    def test_state_shapes_and_commands(self):
        state = init_curriculum_state(4)
        command = command_for_level(jax.random.PRNGKey(0), state.level)
        self.assertEqual(state.level.shape, (4,))
        self.assertEqual(command.shape, (4, 3))
