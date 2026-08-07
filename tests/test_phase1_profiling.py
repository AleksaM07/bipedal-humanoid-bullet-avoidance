import argparse
import json
import tempfile
import time
import unittest
from pathlib import Path

from phase1_profiling import Phase1Profiler, actual_physics_backend
from train import apply_technical_smoke_args, resolve_physics_backend


class _Model:
    def __init__(self, impl):
        self.impl = impl
        self._impl = object()


class Phase1ProfilingTest(unittest.TestCase):
    def test_actual_backend_uses_converted_model(self):
        self.assertEqual(actual_physics_backend(_Model("jax")), "mjx_jax")
        self.assertEqual(actual_physics_backend(_Model("warp")), "mjx_warp")
        self.assertEqual(actual_physics_backend(_Model("cpp")), "mujoco_cpu")

    def test_backend_resolution_rejects_conflict(self):
        self.assertEqual(resolve_physics_backend(None, None), ("mjx_jax", "jax"))
        self.assertEqual(
            resolve_physics_backend("mjx_warp", None),
            ("mjx_warp", "warp"),
        )
        with self.assertRaises(ValueError):
            resolve_physics_backend("mjx_warp", "jax")

    def test_technical_smoke_is_exactly_one_eight_transition_update(self):
        args = argparse.Namespace(technical_smoke=True)
        apply_technical_smoke_args(args)
        self.assertEqual(args.num_envs * args.unroll_length, 8)
        self.assertEqual(args.timesteps, 8)
        self.assertEqual(args.num_minibatches, 1)
        self.assertEqual(args.updates_per_batch, 1)

    def test_profile_artifacts_and_heartbeat(self):
        messages = []
        with tempfile.TemporaryDirectory() as directory:
            profiler = Phase1Profiler(
                output_dir=Path(directory),
                log=messages.append,
                heartbeat_seconds=0.01,
            )
            profiler.record_compile_signature("rollout", "(4, 2)")
            with profiler.stage("compile/rollout", update_index=0):
                time.sleep(0.03)
            json_path, markdown_path = profiler.finish()
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertTrue(markdown_path.exists())
            self.assertEqual(
                payload["compile_observations"]["rollout_compile_count"],
                1,
            )
            self.assertTrue(any("still_running=true" in item for item in messages))


if __name__ == "__main__":
    unittest.main()
