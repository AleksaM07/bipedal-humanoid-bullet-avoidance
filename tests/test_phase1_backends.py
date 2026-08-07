import unittest
from typing import NamedTuple
from types import SimpleNamespace
from unittest import mock

import jax.numpy as jnp

from phase1_backends import (
    resolve_warp_capacities,
    resolve_warp_graph_mode,
    select_data,
)


class FakeDataWithoutWhere(NamedTuple):
    qpos: jnp.ndarray
    static_value: int


class WarpCapacityTests(unittest.TestCase):
    def test_defaults_follow_official_batch_semantics(self) -> None:
        plan = resolve_warp_capacities(num_worlds=512)

        self.assertEqual(plan.naconmax, 8 * 512)
        self.assertEqual(plan.njmax, 64)
        self.assertEqual(plan.contacts_per_world, 8)
        self.assertTrue(plan.naconmax_source.startswith("ENGINEERING_DEFAULT"))
        self.assertTrue(plan.njmax_source.startswith("ENGINEERING_DEFAULT"))

    def test_overrides_preserve_total_and_per_world_values(self) -> None:
        plan = resolve_warp_capacities(
            num_worlds=4,
            warp_naconmax=48,
            warp_njmax=96,
        )

        self.assertEqual(plan.naconmax, 48)
        self.assertEqual(plan.njmax, 96)
        self.assertEqual(plan.contacts_per_world, 12)
        self.assertEqual(plan.naconmax_source, "USER_OVERRIDE")
        self.assertEqual(plan.njmax_source, "USER_OVERRIDE")

    def test_rejects_invalid_world_count(self) -> None:
        for num_worlds in (0, -1):
            with self.subTest(num_worlds=num_worlds):
                with self.assertRaisesRegex(ValueError, "num_worlds"):
                    resolve_warp_capacities(num_worlds=num_worlds)

    def test_rejects_total_smaller_than_world_count(self) -> None:
        with self.assertRaisesRegex(ValueError, "total capacity"):
            resolve_warp_capacities(num_worlds=8, warp_naconmax=4)

    def test_graph_mode_falls_back_to_warp_ffi_export(self) -> None:
        class FakeGraphMode:
            WARP = object()
            WARP_STAGED = object()
            WARP_STAGED_EX = object()
            __members__ = {
                "WARP": WARP,
                "WARP_STAGED": WARP_STAGED,
                "WARP_STAGED_EX": WARP_STAGED_EX,
            }

        def fake_import_module(name: str) -> SimpleNamespace:
            if name == "mujoco.mjx.warp":
                return SimpleNamespace()
            if name == "warp._src.jax_experimental.ffi":
                return SimpleNamespace(GraphMode=FakeGraphMode)
            raise ImportError(name)

        with mock.patch(
            "phase1_backends.importlib.import_module",
            side_effect=fake_import_module,
        ):
            self.assertIs(resolve_warp_graph_mode("warp"), FakeGraphMode.WARP)

    def test_warp_select_data_falls_back_when_data_where_is_missing(self) -> None:
        current = FakeDataWithoutWhere(
            qpos=jnp.array([[1.0, 2.0], [3.0, 4.0]]),
            static_value=7,
        )
        replacement = FakeDataWithoutWhere(
            qpos=jnp.array([[10.0, 20.0], [30.0, 40.0]]),
            static_value=9,
        )

        selected = select_data(
            current,
            jnp.array([True, False]),
            replacement,
            "mjx_warp",
        )

        self.assertEqual(selected.static_value, 7)
        self.assertEqual(selected.qpos.tolist(), [[10.0, 20.0], [3.0, 4.0]])


if __name__ == "__main__":
    unittest.main()
