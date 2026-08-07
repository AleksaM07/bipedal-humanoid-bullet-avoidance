import copy
import unittest

import numpy as np

from bvh_reference import load_bvh_reference
from motion.features import load_feature_layout
from motion.manifest import load_motion_manifest
from motion.retargeting import load_target_model_info, retarget_clip
from motion.skeleton_mapping import load_mapping


class MotionLegacyCompatibilityTest(unittest.TestCase):
    def test_new_pipeline_matches_legacy_six_joint_targets_at_source_rate(self):
        manifest = load_motion_manifest("configs/motion/cmu_walk_phase1_v1.yaml")
        manifest = copy.deepcopy(manifest)
        manifest["target"]["control_hz"] = 120
        mapping = load_mapping(manifest["skeleton_mapping"]["resolved_path"])
        layout = load_feature_layout(manifest["feature_config"]["resolved_path"])
        target = load_target_model_info(manifest["target"]["resolved_xml_path"])
        clip_path = manifest["clips"][0]["resolved_path"]
        legacy = load_bvh_reference(
            clip_path,
            target.actuator_joint_names,
            target.default_ctrl,
            target.lower_limits,
            target.upper_limits,
        )
        processed = retarget_clip(
            clip_path,
            manifest=manifest,
            mapping=mapping,
            target=target,
            feature_layout=layout,
        )
        mapped = [
            "left_hip_x",
            "right_hip_x",
            "left_knee_z",
            "right_knee_z",
            "left_ankle_y",
            "right_ankle_y",
        ]
        indices = [target.actuator_joint_names.index(name) for name in mapped]
        self.assertEqual(processed.joint_positions.shape[0], legacy.qpos_targets.shape[0])
        self.assertTrue(
            np.allclose(
                processed.joint_positions[:, indices],
                legacy.qpos_targets[:, indices],
                atol=1e-4,
            )
        )
