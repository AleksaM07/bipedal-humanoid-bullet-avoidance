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

    def test_init_builds_reset_data_template(self) -> None:
        source = _class_method_source("BiomechanicsJoystickEnv", "__init__")
        self.assertIn("self._reset_data_template = mjx.make_data(", source)
        self.assertIn('env/make_reset_data_template', source)

    def test_fresh_reset_data_helper_exists(self) -> None:
        source = _class_method_source(
            "BiomechanicsJoystickEnv",
            "_fresh_reset_data",
        )
        self.assertIn("self._reset_data_template.replace", source)
        self.assertNotIn("mjx.make_data(", source)


if __name__ == "__main__":
    unittest.main()
