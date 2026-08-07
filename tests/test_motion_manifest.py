import copy
import tempfile
import unittest
from pathlib import Path

from motion.dataset import build_motion_dataset
from motion.manifest import load_motion_manifest, manifest_from_txt, stable_json_hash


class MotionManifestTest(unittest.TestCase):
    def test_txt_list_converts_to_manifest(self):
        manifest = manifest_from_txt(
            "BVH_walking_animation/tier1_debug_10.txt",
            dataset_id="test_dataset",
            mapping_path="configs/motion/cmu_to_biomechanics_v1.yaml",
            feature_config_path="configs/motion/amp_features_phase1_v1.yaml",
            xml_path="generated_models/human_male_180cm_75kg_standard_trainfast_v16.xml",
        )
        self.assertEqual(manifest["dataset_id"], "test_dataset")
        self.assertEqual(len(manifest["clips"]), 10)

    def test_manifest_hash_changes_when_manifest_changes(self):
        manifest = load_motion_manifest("configs/motion/cmu_walk_phase1_v1.yaml")
        modified = copy.deepcopy(manifest)
        modified["dataset_id"] = "changed"
        self.assertNotEqual(stable_json_hash(manifest), stable_json_hash(modified))

    def test_missing_clip_reports_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.yaml"
            path.write_text(
                """
schema_version: 1
dataset_id: bad
source_format: bvh
skeleton_mapping: {path: configs/motion/cmu_to_biomechanics_v1.yaml}
feature_config: {path: configs/motion/amp_features_phase1_v1.yaml}
target:
  xml_path: generated_models/human_male_180cm_75kg_standard_trainfast_v16.xml
  control_hz: 50
clips:
  - path: missing.bvh
    enabled: true
""",
                encoding="utf-8",
            )
            _, report = build_motion_dataset(path, report_only=True, no_cache=True)
            self.assertEqual(report["clips"][0]["status"], "rejected")
            self.assertIn("missing.bvh", report["clips"][0]["errors"][0])
