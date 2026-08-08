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
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return ast.get_source_segment(
                        ENV_PATH.read_text(encoding="utf-8"),
                        item,
                    ) or ""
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

    def test_production_batched_reset_before_eager_sample_reset(self) -> None:
        production = (
            Path(__file__).resolve().parents[1] / "amp" / "production.py"
        ).read_text(encoding="utf-8")
        batch_at = production.find('stage("env/reset_batch"')
        sample_at = production.find("sample = env.reset(sample_key)")
        self.assertGreater(batch_at, 0)
        self.assertEqual(sample_at, -1)
        self.assertIn("_refresh_reset_data_template", production)

    def test_train_path_samples_manifest_on_eval_env(self) -> None:
        train_source = (
            Path(__file__).resolve().parents[1] / "train.py"
        ).read_text(encoding="utf-8")
        # Manifest/layout sampling must use eval_env so the train env stays
        # free of eager Warp forwards before jit(vmap(reset)).
        self.assertIn("make_run_manifest(\n            env=eval_env,", train_source)
        self.assertIn(
            "log_training_mode_summary(eval_env, env_config, train_config, run_dir)",
            train_source,
        )


if __name__ == "__main__":
    unittest.main()
