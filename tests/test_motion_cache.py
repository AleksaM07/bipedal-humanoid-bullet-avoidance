import copy
import unittest

from motion.cache import cache_key
from motion.features import load_feature_layout
from motion.manifest import load_motion_manifest
from motion.skeleton_mapping import load_mapping


class MotionCacheTest(unittest.TestCase):
    def test_same_input_same_cache_key(self):
        manifest = load_motion_manifest("configs/motion/cmu_walk_phase1_v1.yaml")
        mapping = load_mapping(manifest["skeleton_mapping"]["resolved_path"])
        layout = load_feature_layout(manifest["feature_config"]["resolved_path"])
        self.assertEqual(
            cache_key(manifest=manifest, mapping=mapping, feature_layout=layout),
            cache_key(manifest=manifest, mapping=mapping, feature_layout=layout),
        )

    def test_mapping_and_xml_changes_invalidate_cache(self):
        manifest = load_motion_manifest("configs/motion/cmu_walk_phase1_v1.yaml")
        mapping = load_mapping(manifest["skeleton_mapping"]["resolved_path"])
        layout = load_feature_layout(manifest["feature_config"]["resolved_path"])
        base = cache_key(manifest=manifest, mapping=mapping, feature_layout=layout)
        mapping_changed = copy.deepcopy(mapping)
        mapping_changed["mapping_id"] = "changed"
        self.assertNotEqual(
            base,
            cache_key(manifest=manifest, mapping=mapping_changed, feature_layout=layout),
        )
        manifest_changed = copy.deepcopy(manifest)
        manifest_changed["target"]["xml_sha256"] = "changed"
        self.assertNotEqual(
            base,
            cache_key(manifest=manifest_changed, mapping=mapping, feature_layout=layout),
        )
