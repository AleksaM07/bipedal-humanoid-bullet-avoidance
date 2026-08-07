import unittest

from motion.dataset import build_motion_dataset


class MotionValidationTest(unittest.TestCase):
    def test_all_ten_clips_have_strict_status_and_reports(self):
        _, report = build_motion_dataset(
            "configs/motion/cmu_walk_phase1_v1.yaml",
            force_rebuild=True,
            no_cache=True,
            report_only=False,
        )
        self.assertEqual(len(report["clips"]), 10)
        statuses = {row["status"] for row in report["clips"]}
        self.assertTrue(statuses <= {"accepted", "accepted_with_warnings", "rejected"})
        self.assertEqual(report["rejected_clip_count"], 0)
        for row in report["clips"]:
            self.assertIn("joint_limits", row)
            self.assertIn("loopability", row)
            self.assertGreater(row["valid_amp_windows"], 0)
