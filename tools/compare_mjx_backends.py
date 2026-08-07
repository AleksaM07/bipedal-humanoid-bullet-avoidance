"""Opt-in numerical comparison of MJX-JAX and integrated MJX-Warp."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import jax
import jax.numpy as jnp
import numpy as np

from config import EnvConfig
from motion.features import extract_policy_motion_features
from motion.manifest import load_yaml
from phase1_profiling import actual_physics_backend
from train import make_environment, wrap_biomechanics_training


def config_for(backend: str, args: argparse.Namespace) -> EnvConfig:
    """Build equivalent Phase 1 environment configs for both backends."""
    return EnvConfig(
        physics_backend=backend,
        playground_impl="warp" if backend == "mjx_warp" else "jax",
        warp_naconmax=args.warp_naconmax,
        warp_njmax=args.warp_njmax,
        warp_graph_mode=args.warp_graph_mode,
        command_profile="forward_slow",
        reference_gait="none",
        xml_path=(
            "generated_models/"
            "human_male_180cm_75kg_standard_trainfast_v16.xml"
        ),
        training_mode=args.training_mode,
        curriculum_enabled=args.training_mode in {
            "phase1_amp_curriculum",
            "phase1_amp_goal",
        },
        goal_conditioned=args.training_mode == "phase1_amp_goal",
    )


def contact_count(data: Any, backend: str) -> Any:
    """Return backend contact counters when the installed API exposes them."""
    value = (
        getattr(getattr(data, "_impl", None), "nacon", None)
        if backend == "mjx_warp"
        else getattr(data, "ncon", None)
    )
    if value is None:
        return None
    array = np.asarray(jax.device_get(value))
    return array.tolist() if array.ndim else int(array)


def run_backend(
    backend: str,
    args: argparse.Namespace,
    keys: jax.Array,
    actions: np.ndarray,
    feature_config: dict[str, Any],
) -> dict[str, Any]:
    """Compile reset/step once and collect an aligned trajectory."""
    env = make_environment(
        config_for(backend, args),
        enable_erfi=False,
        num_envs=args.num_envs,
    )
    actual = actual_physics_backend(env.mjx_model)
    if actual != backend:
        raise RuntimeError(f"backend mismatch: requested={backend} actual={actual}")
    wrapped = wrap_biomechanics_training(env, episode_length=100)
    reset = jax.jit(wrapped.reset)
    step = jax.jit(wrapped.step)

    started = time.perf_counter()
    state = reset(keys)
    jax.block_until_ready(state.reward)
    reset_seconds = time.perf_counter() - started
    initial_qpos = np.asarray(jax.device_get(state.data.qpos))
    initial_qvel = np.asarray(jax.device_get(state.data.qvel))
    zero_action = jnp.asarray(actions[0])
    started = time.perf_counter()
    step_state = step(state, zero_action)
    jax.block_until_ready(step_state.reward)
    step_compile_seconds = time.perf_counter() - started

    trajectory = []
    state = step_state
    for action_index, action in enumerate(actions):
        if action_index > 0:
            state = step(state, jnp.asarray(action))
            jax.block_until_ready(state.reward)
        features = extract_policy_motion_features(
            {"qpos": state.data.qpos, "qvel": state.data.qvel},
            feature_config,
        )
        trajectory.append(
            {
                "qpos": np.asarray(jax.device_get(state.data.qpos)),
                "qvel": np.asarray(jax.device_get(state.data.qvel)),
                "reward": np.asarray(jax.device_get(state.reward)),
                "done": np.asarray(jax.device_get(state.done)),
                "root_height": np.asarray(jax.device_get(state.data.qpos[..., 2])),
                "root_orientation": np.asarray(
                    jax.device_get(state.data.qpos[..., 3:7])
                ),
                "termination_reason": np.asarray(
                    jax.device_get(state.info["termination_reason"])
                ),
                "curriculum_level": np.asarray(
                    jax.device_get(state.info["curriculum_level"])
                ),
                "goal_phase": np.asarray(jax.device_get(state.info["goal_phase"])),
                "amp_features": np.asarray(jax.device_get(features)),
                "contact_count": contact_count(state.data, backend),
            }
        )
    return {
        "backend": backend,
        "actual_backend": actual,
        "substeps": int(env.n_substeps),
        "reset_and_compile_seconds": reset_seconds,
        "step_compile_seconds": step_compile_seconds,
        "initial_qpos": initial_qpos,
        "initial_qvel": initial_qvel,
        "trajectory": trajectory,
    }


def max_difference(left: np.ndarray, right: np.ndarray) -> float:
    """Return a finite maximum absolute difference."""
    return float(np.max(np.abs(left.astype(float) - right.astype(float))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--atol", type=float, default=5e-3)
    parser.add_argument("--warp-naconmax", type=int)
    parser.add_argument("--warp-njmax", type=int)
    parser.add_argument(
        "--warp-graph-mode",
        choices=["warp", "warp_staged", "warp_staged_ex"],
        default="warp",
    )
    parser.add_argument(
        "--training-mode",
        choices=[
            "phase1_amp_ppo",
            "phase1_amp_curriculum",
            "phase1_amp_goal",
        ],
        default="phase1_amp_goal",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/profiling/mjx_backend_comparison.json"),
    )
    args = parser.parse_args()
    if not args.execute:
        print(
            "dry_run=true; pass --execute in CUDA-enabled WSL to compile and "
            "compare both backends"
        )
        return
    try:
        gpu = jax.devices("gpu")[0]
    except (RuntimeError, IndexError) as exc:
        raise SystemExit(
            "Comparison requires a JAX GPU; CPU fallback is disabled."
        ) from exc
    jax.config.update("jax_default_device", gpu)

    keys = jax.random.split(jax.random.PRNGKey(args.seed), args.num_envs)
    base = np.linspace(-0.15, 0.15, 18, dtype=np.float32)
    actions = np.stack(
        [
            np.broadcast_to(
                np.sin(index + 1) * base,
                (args.num_envs, 18),
            )
            for index in range(args.steps)
        ]
    )
    feature_config = load_yaml(
        PROJECT_ROOT / "configs/motion/amp_features_phase1_v2.yaml"
    )
    runs = {
        backend: run_backend(backend, args, keys, actions, feature_config)
        for backend in ("mjx_jax", "mjx_warp")
    }
    jax_steps = runs["mjx_jax"]["trajectory"]
    warp_steps = runs["mjx_warp"]["trajectory"]
    fields = (
        "qpos",
        "qvel",
        "reward",
        "root_height",
        "root_orientation",
        "amp_features",
    )
    differences = {
        field: max(
            max_difference(a[field], b[field])
            for a, b in zip(jax_steps, warp_steps)
        )
        for field in fields
    }
    initial_differences = {
        "qpos": max_difference(
            runs["mjx_jax"]["initial_qpos"],
            runs["mjx_warp"]["initial_qpos"],
        ),
        "qvel": max_difference(
            runs["mjx_jax"]["initial_qvel"],
            runs["mjx_warp"]["initial_qvel"],
        ),
    }
    exact_fields = ("done", "termination_reason", "curriculum_level", "goal_phase")
    exact_matches = {
        field: all(
            np.array_equal(a[field], b[field])
            for a, b in zip(jax_steps, warp_steps)
        )
        for field in exact_fields
    }
    finite = all(
        np.isfinite(step[field]).all()
        for run in runs.values()
        for step in run["trajectory"]
        for field in fields
    )
    status = (
        "PASS"
        if finite
        and all(value <= args.atol for value in differences.values())
        and all(value <= args.atol for value in initial_differences.values())
        and all(exact_matches.values())
        else "REVIEW"
    )
    report = {
        "status": status,
        "device": str(gpu),
        "seed": args.seed,
        "same_actions": True,
        "physics_autodiff_used": False,
        "absolute_tolerance": args.atol,
        "max_absolute_differences": differences,
        "initial_state_max_absolute_differences": initial_differences,
        "exact_matches": exact_matches,
        "finite": finite,
        "substeps_match": runs["mjx_jax"]["substeps"] == runs["mjx_warp"]["substeps"],
        "contact_counts": {
            backend: [step["contact_count"] for step in run["trajectory"]]
            for backend, run in runs.items()
        },
        "timings": {
            backend: {
                "reset_and_compile_seconds": run["reset_and_compile_seconds"],
                "step_compile_seconds": run["step_compile_seconds"],
            }
            for backend, run in runs.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
