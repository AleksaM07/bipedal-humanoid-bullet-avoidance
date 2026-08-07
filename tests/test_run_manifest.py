import unittest
from pathlib import Path

from phase1_manifest import motion_hashes, sha256_file, sha256_json


class RunManifestTest(unittest.TestCase):
    def test_manifest_hashes_file_contents(self):
        tmp_path = Path(self._testMethodName)
        tmp_path.mkdir(exist_ok=True)
        try:
            first = tmp_path / "first.txt"
            second = tmp_path / "second.txt"
            first.write_text("alpha", encoding="utf-8")
            second.write_text("beta", encoding="utf-8")

            self.assertNotEqual(sha256_file(first), sha256_file(second))
            self.assertEqual(
                sha256_json({"b": 1, "a": 2}),
                sha256_json({"a": 2, "b": 1}),
            )
        finally:
            for path in tmp_path.glob("*"):
                path.unlink()
            tmp_path.rmdir()

    def test_motion_hashes_use_null_for_no_motion(self):
        hashes = motion_hashes(None)
        self.assertIsNone(hashes["motion_input_paths"])
        self.assertIsNone(hashes["motion_input_sha256"])
        self.assertIsNone(hashes["motion_clip_sha256"])
