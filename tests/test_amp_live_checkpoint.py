import unittest

from amp.live_ppo import run_live_amp_ppo_smoke


class AMPLiveCheckpointTest(unittest.TestCase):
    def test_live_checkpoint_resume_keeps_amp_state(self):
        result = run_live_amp_ppo_smoke("artifacts/test_amp_live_checkpoint", updates=1)
        self.assertEqual(result["resume_step"], 1)
        self.assertGreater(result["resume_replay_size"], 0)
        self.assertIsNotNone(result["metadata_xml_hash"])
