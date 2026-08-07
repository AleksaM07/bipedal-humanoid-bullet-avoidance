import unittest

import numpy as np

from motion.bvh_loader import load_bvh_clip
from motion.skeleton_mapping import (
    apply_axis_mapping,
    load_mapping,
    mapping_summary,
    validate_required_mapping,
)


class MotionMappingTest(unittest.TestCase):
    def test_required_mapping_and_statuses(self):
        mapping = load_mapping("configs/motion/cmu_to_biomechanics_v1.yaml")
        validate_required_mapping(
            mapping,
            {
                "left_hip_x",
                "right_hip_x",
                "left_knee_z",
                "right_knee_z",
                "left_ankle_y",
                "right_ankle_y",
            },
        )
        summary = mapping_summary(mapping)
        self.assertEqual(summary["status_counts"]["mapped_with_documented_transform"], 6)
        self.assertGreaterEqual(summary["status_counts"]["ambiguous"], 1)
        self.assertGreaterEqual(summary["status_counts"]["ignored_for_phase1"], 1)

    def test_sign_scale_offset_transform(self):
        mapping = load_mapping("configs/motion/cmu_to_biomechanics_v1.yaml")
        clip = load_bvh_clip("BVH_walking_animation/cmuconvert-max-01-09/02/02_01.bvh")
        row = next(
            target
            for source in mapping["joint_mappings"]
            for target in source["target_joints"]
            if target["name"] == "left_knee_z"
        )
        row = {"source_joint": "LeftKnee", **row}
        values = apply_axis_mapping(clip, row)
        self.assertTrue(np.all(values <= 1e-6))
        self.assertGreater(float(np.max(np.abs(values))), 0.01)
