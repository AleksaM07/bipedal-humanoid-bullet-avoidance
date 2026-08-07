"""Audit installed MJX backend APIs and optionally convert the Phase 1 model."""

from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import jax
import mujoco
from mujoco import mjx

from config import EnvConfig
from phase1_backends import available_warp_graph_modes
from phase1_profiling import actual_physics_backend, software_hardware_report
from train import make_environment


def package_version(name: str) -> str | None:
    """Return an installed package version without failing on optional deps."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def graph_modes() -> list[str]:
    """Return Warp graph modes exposed by the installed MJX package."""
    try:
        return available_warp_graph_modes()
    except RuntimeError:
        return []


def conversion_check(backend: str) -> dict[str, Any]:
    """Build the exact v16 Phase 1 environment and prove its actual backend."""
    impl = "warp" if backend == "mjx_warp" else "jax"
    config = EnvConfig(
        playground_impl=impl,
        physics_backend=backend,
        command_profile="forward_slow",
        reference_gait="none",
        xml_path=(
            "generated_models/"
            "human_male_180cm_75kg_standard_trainfast_v16.xml"
        ),
        training_mode="phase1_amp_ppo",
    )
    try:
        env = make_environment(config, enable_erfi=False, num_envs=1)
        actual = actual_physics_backend(env.mjx_model)
        result = {
            "status": "PASS" if actual == backend else "BACKEND_MISMATCH",
            "requested": backend,
            "actual": actual,
            "model_impl": str(getattr(env.mjx_model, "impl", None)),
            "nq": int(env.mj_model.nq),
            "nv": int(env.mj_model.nv),
            "nu": int(env.mj_model.nu),
            "nbody": int(env.mj_model.nbody),
            "ngeom": int(env.mj_model.ngeom),
            "nsite": int(env.mj_model.nsite),
        }
    except Exception as exc:
        result = {
            "status": "UNAVAILABLE",
            "requested": backend,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute-conversion",
        action="store_true",
        help="Opt in to model conversion for both backends.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/profiling/mjx_backend_audit.json"),
    )
    args = parser.parse_args()

    report: dict[str, Any] = {
        "hardware_software": software_hardware_report(),
        "versions": {
            name: package_version(name)
            for name in (
                "mujoco",
                "mujoco-mjx",
                "warp-lang",
                "mujoco-warp",
                "jax",
                "jaxlib",
            )
        },
        "api": {
            "mjx.put_model": str(inspect.signature(mjx.put_model)),
            "mjx.make_data": str(inspect.signature(mjx.make_data)),
            "put_model_supports_impl": "impl" in inspect.signature(
                mjx.put_model
            ).parameters,
            "make_data_supports_impl": "impl" in inspect.signature(
                mjx.make_data
            ).parameters,
            "warp_graph_modes": graph_modes(),
        },
        "repository_code_path": {
            "model_conversion": (
                "biomechanics_env.py:BiomechanicsJoystickEnv.__init__ -> "
                "mjx.put_model(mj_model, impl=config.impl)"
            ),
            "data_creation": (
                "biomechanics_env.py:BiomechanicsJoystickEnv.reset -> "
                "mjx_env.make_data(mjx_model, impl=config.impl)"
            ),
            "physics_autodiff_used": False,
            "physics_autodiff_evidence": (
                "amp/production.py differentiates losses.compute_ppo_loss only "
                "with respect to PPONetworkParams; env rollout output is a fixed "
                "Transition argument to the PPO gradient kernel."
            ),
        },
        "conversion_checks": {},
    }
    if args.execute_conversion:
        for backend in ("mjx_jax", "mjx_warp"):
            report["conversion_checks"][backend] = conversion_check(backend)
    else:
        report["conversion_checks"]["status"] = (
            "NOT_RUN; pass --execute-conversion (this may compile/initialize CUDA)"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
