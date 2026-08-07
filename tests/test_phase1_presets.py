import unittest

from phase1_presets import (
    PRESET_NOT_IMPLEMENTED_MESSAGE,
    V16_XML,
    available_presets,
    get_preset,
)


class Phase1PresetsTest(unittest.TestCase):
    def test_phase1_infrastructure_preset_uses_v16_without_erfi_or_dr(self):
        preset = get_preset("phase1_infrastructure_v16")
        self.assertEqual(preset["env"]["xml_path"], V16_XML)
        self.assertEqual(preset["env"]["env_version"], "standard")
        self.assertFalse(preset["train"]["with_erfi"])
        self.assertFalse(preset["train"]["with_domain_randomization"])

    def test_amp_curriculum_and_goal_presets_are_active(self):
        self.assertIn("phase1_amp_bootstrap_v16", available_presets())
        amp = get_preset("phase1_amp_bootstrap_v16")
        self.assertTrue(amp["train"]["amp_enabled"])
        self.assertEqual(amp["env"]["xml_path"], V16_XML)
        curriculum = get_preset("phase1_locomotion_curriculum_v16")
        goal = get_preset("phase1_goal_locomotion_v16")
        self.assertTrue(curriculum["train"]["curriculum_enabled"])
        self.assertTrue(goal["train"]["goal_enabled"])
        self.assertEqual(goal["env"]["xml_path"], V16_XML)
        self.assertIn("Preset exists", PRESET_NOT_IMPLEMENTED_MESSAGE)
