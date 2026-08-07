import unittest

import numpy as np

from motion.dataset import build_motion_dataset
from motion.features import load_feature_layout
from motion.manifest import load_motion_manifest
from motion.retargeting import load_target_model_info, retarget_clip
from motion.skeleton_mapping import load_mapping


class MotionRetargetingTest(unittest.TestCase):
    def test_retargeted_clip_shapes_are_static_and_finite(self):
        manifest = load_motion_manifest("configs/motion/cmu_walk_phase1_v1.yaml")
        mapping = load_mapping(manifest["skeleton_mapping"]["resolved_path"])
        layout = load_feature_layout(manifest["feature_config"]["resolved_path"])
        target = load_target_model_info(manifest["target"]["resolved_xml_path"])
        clip = retarget_clip(
            manifest["clips"][0]["resolved_path"],
            manifest=manifest,
            mapping=mapping,
            target=target,
            feature_layout=layout,
        )
        self.assertEqual(clip.qpos.shape[1], target.nq)
        self.assertEqual(clip.qvel.shape[1], target.nv)
        self.assertEqual(clip.features.shape[1], layout["feature_dim"])
        self.assertTrue(np.all(np.isfinite(clip.features)))

    def test_dataset_padding_shapes(self):
        dataset, report = build_motion_dataset(
            "configs/motion/cmu_walk_phase1_v1.yaml",
            force_rebuild=True,
            no_cache=True,
        )
        self.assertEqual(report["accepted_clip_count"], 10)
        self.assertEqual(dataset.features.shape[0], 10)
        self.assertEqual(dataset.valid_frame_mask.shape[:2], dataset.features.shape[:2])
