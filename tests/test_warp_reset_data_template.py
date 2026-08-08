"""Guards against allocating MJX-Warp Data under jax.vmap(reset).

This file intentionally avoids importing jax/mujoco so it can run on CPU-only
laptops without the training venv.
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / "biomechanics_env.py"


def _class_method_source(class_name: str, method_name: str) -> str:
    tree = ast.parse(ENV_PATH.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if item.name == method_name:
                        return (
                            ast.get_source_segment(
                                ENV_PATH.read_text(encoding="utf-8"),
                                item,
                            )
                            or ""
                        )
    raise AssertionError(f"missing {class_name}.{method_name}")


class WarpResetDataTemplateTests(unittest.TestCase):
    def test_reset_uses_prebuilt_template_helper(self) -> None:
        source = _class_method_source("BiomechanicsJoystickEnv", "reset")
        self.assertIn("self._fresh_reset_data()", source)
        self.assertNotIn("mjx.make_data(", source)

    def test_init_refreshes_reset_data_template(self) -> None:
        source = _class_method_source("BiomechanicsJoystickEnv", "__init__")
        self.assertIn("self._refresh_reset_data_template()", source)

    def test_refresh_reset_data_template_allocates_outside_vmap(self) -> None:
        source = _class_method_source(
            "BiomechanicsJoystickEnv",
            "_refresh_reset_data_template",
        )
        self.assertIn("self._reset_data_template = mjx.make_data(", source)
        self.assertIn("env/make_reset_data_template", source)

    def test_fresh_reset_data_helper_exists(self) -> None:
        source = _class_method_source(
            "BiomechanicsJoystickEnv",
            "_fresh_reset_data",
        )
        self.assertIn("self._reset_data_template.replace", source)
        self.assertNotIn("mjx.make_data(", source)

    def test_observation_dim_sizes_helper_exists(self) -> None:
        source = _class_method_source(
            "BiomechanicsJoystickEnv",
            "observation_dim_sizes",
        )
        self.assertIn("actor_observation_size", source)
        self.assertIn("critic_observation_size", source)

    def test_production_skips_eager_sample_reset(self) -> None:
        production = (PROJECT_ROOT / "amp" / "production.py").read_text(
            encoding="utf-8"
        )
        self.assertIn('stage("env/reset_batch"', production)
        self.assertNotIn("sample = env.reset(sample_key)", production)

    def test_warp_startup_skips_metadata_physics_reset(self) -> None:
        train_source = (PROJECT_ROOT / "train.py").read_text(encoding="utf-8")
        self.assertIn("warp_skip_metadata_reset", train_source)
        self.assertIn("reset_env=not warp_skip_metadata_reset", train_source)
        manifest = (PROJECT_ROOT / "phase1_manifest.py").read_text(encoding="utf-8")
        self.assertIn("reset_env: bool = True", manifest)
        self.assertIn("observation_dim_sizes()", manifest)

    def test_warp_motion_init_avoids_select_data_under_vmap(self) -> None:
        sample_source = _class_method_source(
            "BiomechanicsJoystickEnv",
            "_sample_reset_data",
        )
        warp_source = _class_method_source(
            "BiomechanicsJoystickEnv",
            "_sample_reset_data_warp",
        )
        self.assertIn('self._physics_backend == "mjx_warp"', sample_source)
        self.assertIn("self._sample_reset_data_warp(", sample_source)
        self.assertNotIn("select_data(", warp_source)
        self.assertIn("self._build_reset_data(", warp_source)


if __name__ == "__main__":
    unittest.main()
