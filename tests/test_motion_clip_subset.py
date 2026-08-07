import unittest

from motion.dataset import build_motion_dataset


class MotionClipSubsetTest(unittest.TestCase):
    def test_amp_initial_subset_has_four_usable_clips(self):
        _, report = build_motion_dataset(
            "configs/motion/cmu_walk_amp_initial_v1.yaml",
            force_rebuild=True,
            no_cache=True,
        )
        self.assertEqual(report["accepted_clip_count"], 4)
        self.assertEqual(report["rejected_clip_count"], 0)
        self.assertTrue(all(row["classification"]["usable_for_amp"] for row in report["clips"]))
