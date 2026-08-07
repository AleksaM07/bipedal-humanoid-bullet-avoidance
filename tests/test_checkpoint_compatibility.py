import json
import unittest
from pathlib import Path

from phase1_manifest import validate_resume_compatibility


class CheckpointCompatibilityTest(unittest.TestCase):
    def test_legacy_checkpoint_metadata_shape_fallback(self):
        tmp_path = Path(self._testMethodName)
        checkpoint = tmp_path / "000000000001"
        checkpoint.mkdir(parents=True, exist_ok=True)
        try:
            (checkpoint / "ppo_network_config.json").write_text(
                json.dumps(
                    {
                        "action_size": 18,
                        "observation_size": {
                            "state": {"shape": [116]},
                            "privileged_state": {"shape": [543]},
                        },
                    }
                ),
                encoding="utf-8",
            )
            manifest = {
                "action_size": 18,
                "actor_observation_size": 116,
                "critic_observation_size": 543,
                "nq": 40,
                "nv": 39,
                "nu": 18,
                "xml_sha256": "current",
            }

            warnings = validate_resume_compatibility(
                restore_checkpoint=checkpoint,
                current_manifest=manifest,
                allow_xml_hash_mismatch=False,
            )
            self.assertTrue(warnings)
            self.assertIn("legacy checkpoint", warnings[0])
        finally:
            for path in sorted(tmp_path.rglob("*"), reverse=True):
                if path.is_file():
                    path.unlink()
                else:
                    path.rmdir()
            if tmp_path.exists():
                tmp_path.rmdir()

    def test_new_manifest_xml_hash_mismatch_requires_override(self):
        tmp_path = Path(self._testMethodName)
        run_dir = tmp_path / "run"
        checkpoint = run_dir / "checkpoints" / "000000000001"
        checkpoint.mkdir(parents=True, exist_ok=True)
        try:
            previous = {
                "action_size": 18,
                "actor_observation_size": 116,
                "critic_observation_size": 543,
                "nq": 40,
                "nv": 39,
                "nu": 18,
                "xml_sha256": "old",
            }
            (run_dir / "run_manifest.json").write_text(
                json.dumps(previous),
                encoding="utf-8",
            )
            current = dict(previous)
            current["xml_sha256"] = "new"

            with self.assertRaisesRegex(ValueError, "XML hash mismatch"):
                validate_resume_compatibility(
                    restore_checkpoint=checkpoint,
                    current_manifest=current,
                    allow_xml_hash_mismatch=False,
                )

            warnings = validate_resume_compatibility(
                restore_checkpoint=checkpoint,
                current_manifest=current,
                allow_xml_hash_mismatch=True,
            )
            self.assertIn("XML hash mismatch", warnings[0])
        finally:
            for path in sorted(tmp_path.rglob("*"), reverse=True):
                if path.is_file():
                    path.unlink()
                else:
                    path.rmdir()
            if tmp_path.exists():
                tmp_path.rmdir()

    def test_resume_rejects_physics_backend_mismatch(self):
        tmp_path = Path(self._testMethodName)
        run_dir = tmp_path / "run"
        checkpoint = run_dir / "checkpoints" / "000000000001"
        checkpoint.mkdir(parents=True, exist_ok=True)
        try:
            previous = {
                "action_size": 18,
                "actor_observation_size": 116,
                "critic_observation_size": 543,
                "nq": 40,
                "nv": 39,
                "nu": 18,
                "xml_sha256": "same",
                "physics_backend": "mjx_jax",
            }
            (run_dir / "run_manifest.json").write_text(
                json.dumps(previous),
                encoding="utf-8",
            )
            current = dict(previous)
            current["physics_backend"] = "mjx_warp"

            with self.assertRaisesRegex(ValueError, "backend mismatch"):
                validate_resume_compatibility(
                    restore_checkpoint=checkpoint,
                    current_manifest=current,
                    allow_xml_hash_mismatch=False,
                )
        finally:
            for path in sorted(tmp_path.rglob("*"), reverse=True):
                if path.is_file():
                    path.unlink()
                else:
                    path.rmdir()
            if tmp_path.exists():
                tmp_path.rmdir()
