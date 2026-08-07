import unittest

from phase1_presets import V16_XML, get_preset


class AMPPresetTest(unittest.TestCase):
    def test_amp_bootstrap_preset_is_opt_in_and_v16(self):
        preset = get_preset("phase1_amp_bootstrap_v16")
        self.assertTrue(preset["train"]["amp_enabled"])
        self.assertEqual(preset["env"]["xml_path"], V16_XML)
        self.assertFalse(preset["train"]["with_erfi"])
        self.assertFalse(preset["train"]["with_domain_randomization"])
