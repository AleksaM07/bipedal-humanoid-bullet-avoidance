import unittest

import numpy as np

from motion.dataset import build_motion_dataset


class MotionScalingTest(unittest.TestCase):
    def test_fixed_inches_scale_produces_reasonable_walk_speeds(self):
        dataset, report = build_motion_dataset(
            "configs/motion/cmu_walk_phase1_v1.yaml",
            force_rebuild=True,
            no_cache=True,
        )
        speeds = [row["average_root_speed"] for row in report["clips"]]
        self.assertEqual(dataset.metadata["manifest"]["preprocessing"]["scaling"]["method"], "fixed_scale")
        self.assertAlmostEqual(
            dataset.metadata["manifest"]["preprocessing"]["scaling"]["fixed_scale"],
            0.0254,
        )
        self.assertGreater(float(np.mean(speeds)), 0.35)
        self.assertLess(float(np.mean(speeds)), 0.85)
        self.assertEqual(dataset.metadata["cache_key"], report["cache_key"])
