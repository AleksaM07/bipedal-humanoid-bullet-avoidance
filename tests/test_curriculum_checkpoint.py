import tempfile
import unittest

from curriculum import init_curriculum_state, load_curriculum_checkpoint, save_curriculum_checkpoint


class CurriculumCheckpointTest(unittest.TestCase):
    def test_checkpoint_roundtrip(self):
        state = init_curriculum_state(3, start_level=2)
        with tempfile.TemporaryDirectory() as tmp:
            path = f"{tmp}/curriculum.npz"
            save_curriculum_checkpoint(path, state)
            loaded = load_curriculum_checkpoint(path)
        self.assertEqual(loaded.level.shape, state.level.shape)
        self.assertEqual(int(loaded.level[0]), 2)
