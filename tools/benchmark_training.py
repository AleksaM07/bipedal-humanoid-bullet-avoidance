"""Opt-in Phase 1 throughput benchmark for the existing training stack.

The default benchmark measures vectorized environment rollout throughput without
changing PPO or environment code. Use ``--ppo-smoke`` only when you explicitly
want the script to launch short PPO debug runs.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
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

from config import (
    PROJECT_ROOT,
    EnvConfig,
    TrainConfig,
    default_biomechanics_ppo_config,
    expand_reference_gait_files,
)
from train import (
    env_steps_per_training_block,
    make_environment,
    make_ppo_config,
    patch_jax_for_brax_compatibility,
    run_training,
    wrap_biomechanics_training,
)
from phase1_profiling import actual_physics_backend
from phase1_backends import backend_dependency_report, resolve_warp_capacities


DEFAULT_CSV = (
    PROJECT_ROOT / "artifacts" / "benchmarks" / "phase1_physics_backend_benchmark.csv"
)
DEFAULT_JSON = (
    PROJECT_ROOT
    / "artifacts"
    / "benchmarks"
    / "phase1_physics_backend_benchmark.json"
)


def run_text(command: list[str]) -> str | None:
    try:
        return subprocess.check_output(
            command,
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    except Exception:
        return None


def git_commit() -> str | None:
    return run_text(["git", "rev-parse", "HEAD"])


def gpu_name() -> str | None:
    nvidia = run_text(
        [
            "nvidia-smi",
            "--query-gpu=name",
            "--format=csv,noheader",
        ]
    )
    if nvidia:
        return nvidia.splitlines()[0].strip()
    try:
        gpus = jax.devices("gpu")
    except RuntimeError:
        return None
    return None if not gpus else str(gpus[0])


def gpu_memory_mib() -> dict[str, int] | None:
    raw = run_text(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    if raw is None:
        return None
    first = raw.splitlines()[0]
    try:
        used, total = [int(value.strip()) for value in first.split(",")]
    except ValueError:
        return None
    return {"used_mib": used, "total_mib": total}


def make_env_config(args: argparse.Namespace) -> EnvConfig:
    reference_files = None
    if args.reference_gait == "bvh" and args.reference_gait_file is not None:
        if args.reference_gait_file.suffix.lower() == ".txt":
            reference_files = expand_reference_gait_files(
                None,
                [args.reference_gait_file],
            )
        else:
            reference_files = [str(args.reference_gait_file)]
    impl = "warp" if args.physics_backend == "mjx_warp" else "jax"
    return EnvConfig(
        env_version=args.env_version,
        playground_impl=impl,
        physics_backend=args.physics_backend,
        warp_naconmax=args.warp_naconmax,
        warp_njmax=args.warp_njmax,
        warp_graph_mode=args.warp_graph_mode,
        command_profile=args.command_profile,
        reference_gait=args.reference_gait,
        reference_gait_file=reference_files,
        reference_target_observation=args.reference_gait == "bvh",
        xml_path=str(args.xml_path) if args.xml_path is not None else None,
        legacy_action_prior=args.legacy_action_prior,
        action_smoothing=args.action_smoothing,
        accurate_physics=not args.fast_physics,
    )


def benchmark_env_rollout(
    args: argparse.Namespace,
    env_config: EnvConfig,
    num_envs: int,
) -> dict[str, Any]:
    result: dict[str, Any] = common_result_fields(args, env_config, num_envs)
    result.update(
        {
            "mode": "env_rollout",
            "rollout_length": args.rollout_steps,
            "measured_rollout_steps": args.rollout_steps,
            "ppo_updates_per_s": None,
            "ppo_updates_measured": False,
            "status": "started",
        }
    )
    try:
        patch_jax_for_brax_compatibility()
        result["gpu_memory_before_make_env"] = gpu_memory_mib()
        start = time.perf_counter()
        env = make_environment(
            env_config,
            enable_erfi=args.with_erfi,
            num_envs=num_envs,
        )
        wrapped_env = wrap_biomechanics_training(
            env,
            episode_length=args.episode_length,
            action_repeat=1,
            randomization_fn=None,
        )
        result["make_env_s"] = time.perf_counter() - start
        result["action_size"] = int(env.action_size)
        result["requested_physics_backend"] = env_config.physics_backend
        result["actual_physics_backend"] = actual_physics_backend(env.mjx_model)
        if result["actual_physics_backend"] != env_config.physics_backend:
            raise RuntimeError(
                "backend mismatch: "
                f"requested={env_config.physics_backend}, "
                f"actual={result['actual_physics_backend']}"
            )
        result["xml"] = str(getattr(env, "xml_path", env_config.xml_path))
        result["substeps"] = getattr(env, "n_substeps", None)
        result["gpu_memory_after_make_env"] = gpu_memory_mib()
        if env_config.physics_backend == "mjx_warp":
            result["warp_capacity_plan"] = resolve_warp_capacities(
                num_envs,
                env_config.warp_naconmax,
                env_config.warp_njmax,
            ).to_dict()

        reset = jax.jit(wrapped_env.reset)
        step = jax.jit(wrapped_env.step)
        rng = jax.random.PRNGKey(args.seed)
        reset_keys = jax.random.split(rng, num_envs)

        compile_start = time.perf_counter()
        state = reset(reset_keys)
        action = jnp.zeros((num_envs, env.action_size), dtype=jnp.float32)
        state = step(state, action)
        jax.block_until_ready(state.reward)
        result["compile_time_s"] = time.perf_counter() - compile_start
        result["gpu_memory_after_compile"] = gpu_memory_mib()

        warmup_start = time.perf_counter()
        for _ in range(args.warmup_steps):
            state = step(state, action)
        jax.block_until_ready(state.reward)
        result["warmup_time_s"] = time.perf_counter() - warmup_start
        result["gpu_memory_after_warmup"] = gpu_memory_mib()

        rollout_start = time.perf_counter()
        for _ in range(args.rollout_steps):
            state = step(state, action)
        jax.block_until_ready(state.reward)
        rollout_s = time.perf_counter() - rollout_start
        env_steps = num_envs * args.rollout_steps
        result["rollout_wall_time_s"] = rollout_s
        result["environment_steps"] = env_steps
        result["env_steps_per_s"] = env_steps / rollout_s if rollout_s > 0 else None
        result["gpu_memory_after_steady_state_rollout"] = gpu_memory_mib()
        result["gpu_memory_after"] = result["gpu_memory_after_steady_state_rollout"]
        result["status"] = "ok"
    except Exception as exc:
        result["status"] = "failed"
        result["error_type"] = type(exc).__name__
        result["error"] = str(exc)
        result["gpu_memory_after"] = gpu_memory_mib()
    return result


def benchmark_ppo_smoke(
    args: argparse.Namespace,
    env_config: EnvConfig,
    num_envs: int,
) -> dict[str, Any]:
    rl_defaults = default_biomechanics_ppo_config()
    batch_size = min(args.batch_size, max(num_envs, 1))
    train_config = TrainConfig(
        seed=args.seed,
        num_timesteps=args.ppo_timesteps,
        num_evals=0,
        num_envs=num_envs,
        num_eval_envs=1,
        episode_length=args.episode_length,
        unroll_length=args.unroll_length,
        batch_size=batch_size,
        num_minibatches=args.num_minibatches,
        num_updates_per_batch=args.num_updates_per_batch,
        with_erfi=args.with_erfi,
        with_domain_randomization=args.with_domain_randomization,
        save_checkpoints=False,
        run_tag=f"phase1_benchmark_{num_envs}",
        debug_run=False,
        bare=not args.with_erfi and not args.with_domain_randomization,
    )
    result = common_result_fields(args, env_config, num_envs)
    result.update(
        {
            "mode": "ppo_train_step",
            "rollout_length": args.unroll_length,
            "measured_rollout_steps": args.unroll_length,
            "batch_size": batch_size,
            "ppo_updates_measured": True,
            "status": "started",
            "default_training_block_env_steps": env_steps_per_training_block(
                rl_defaults
            ),
        }
    )
    start = time.perf_counter()
    try:
        result["gpu_memory_before_ppo"] = gpu_memory_mib()
        run_dir = run_training(env_config, train_config, args.ppo_out)
        wall_time = time.perf_counter() - start
        rl_config = make_ppo_config(train_config)
        updates = max(1, int(args.ppo_timesteps / env_steps_per_training_block(rl_config)))
        result["wall_time_s"] = wall_time
        result["environment_steps"] = args.ppo_timesteps
        result["ppo_updates"] = updates
        result["ppo_updates_per_s"] = updates / wall_time if wall_time > 0 else None
        result["env_steps_per_s"] = (
            args.ppo_timesteps / wall_time if wall_time > 0 else None
        )
        result["run_dir"] = str(run_dir.relative_to(PROJECT_ROOT))
        result["gpu_memory_after_ppo_update"] = gpu_memory_mib()
        result["gpu_memory_after"] = result["gpu_memory_after_ppo_update"]
        result["status"] = "ok"
    except Exception as exc:
        result["wall_time_s"] = time.perf_counter() - start
        result["status"] = "failed"
        result["error_type"] = type(exc).__name__
        result["error"] = str(exc)
        result["gpu_memory_after"] = gpu_memory_mib()
    return result


def common_result_fields(
    args: argparse.Namespace,
    env_config: EnvConfig,
    num_envs: int,
) -> dict[str, Any]:
    return {
        "seed": args.seed,
        "num_envs": num_envs,
        "batch_size": args.batch_size,
        "episode_length": args.episode_length,
        "unroll_length": args.unroll_length,
        "discount": args.discount,
        "gae_lambda": args.gae_lambda,
        "reference_gait": env_config.reference_gait,
        "physics_backend": env_config.physics_backend,
        "erfi": args.with_erfi,
        "domain_randomization": args.with_domain_randomization,
        "git_commit": git_commit(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "jax_version": jax.__version__,
        "jax_backend": jax.default_backend(),
        "devices": [str(device) for device in jax.devices()],
        "backend_packages": backend_dependency_report(),
        "gpu": gpu_name(),
        "jax_memory_env": {
            "XLA_PYTHON_CLIENT_PREALLOCATE": os.environ.get(
                "XLA_PYTHON_CLIENT_PREALLOCATE"
            ),
            "XLA_PYTHON_CLIENT_MEM_FRACTION": os.environ.get(
                "XLA_PYTHON_CLIENT_MEM_FRACTION"
            ),
            "XLA_PYTHON_CLIENT_ALLOCATOR": os.environ.get(
                "XLA_PYTHON_CLIENT_ALLOCATOR"
            ),
        },
        "gpu_memory_measurement_note": (
            "nvidia-smi device total usage snapshot; not a reliable process "
            "peak allocation when JAX preallocation is active"
        ),
        "gpu_memory_before": gpu_memory_mib(),
        "command": " ".join([Path(sys.executable).name, *sys.argv]),
        "xml_config": env_config.xml_path,
        "motion_list_or_file": env_config.reference_gait_file,
        "pid": os.getpid(),
    }


def write_outputs(rows: list[dict[str, Any]], csv_path: Path, json_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    fieldnames = sorted({key for row in rows for key in row})
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value) if isinstance(value, (dict, list)) else value
                    for key, value in row.items()
                }
            )


def parse_num_envs(raw: str) -> list[int]:
    values = [int(item.strip()) for item in raw.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected at least one env count")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--num-envs", type=parse_num_envs, default=[128, 256, 512, 1024]
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--env-version", choices=["standard", "hardcore"], default="standard")
    parser.add_argument(
        "--physics-backend",
        choices=["mjx_jax", "mjx_warp"],
        default="mjx_jax",
    )
    parser.add_argument("--warp-naconmax", type=int)
    parser.add_argument("--warp-njmax", type=int)
    parser.add_argument(
        "--warp-graph-mode",
        choices=["warp", "warp_staged", "warp_staged_ex"],
        default="warp",
    )
    parser.add_argument("--command-profile", default="forward_slow")
    parser.add_argument(
        "--reference-gait", choices=["none", "sine", "bvh"], default="none"
    )
    parser.add_argument(
        "--reference-gait-file",
        type=Path,
        default=PROJECT_ROOT / "BVH_walking_animation" / "tier1_debug_10.txt",
        help="For bvh mode this may be a single BVH or text list.",
    )
    parser.add_argument(
        "--xml-path",
        type=Path,
        default=(
            PROJECT_ROOT
            / "generated_models"
            / "human_male_180cm_75kg_standard_trainfast_v16.xml"
        ),
    )
    parser.add_argument(
        "--legacy-action-prior",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--action-smoothing", type=float, default=0.5)
    parser.add_argument("--fast-physics", action="store_true")
    parser.add_argument("--with-erfi", action="store_true")
    parser.add_argument("--with-domain-randomization", action="store_true")
    parser.add_argument("--episode-length", type=int, default=500)
    parser.add_argument("--unroll-length", type=int, default=20)
    parser.add_argument("--discount", type=float, default=0.97)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-minibatches", type=int, default=8)
    parser.add_argument("--num-updates-per-batch", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--rollout-steps", type=int, default=100)
    parser.add_argument(
        "--mode",
        choices=["env_rollout", "ppo_train_step"],
        default="env_rollout",
    )
    parser.add_argument(
        "--ppo-smoke",
        action="store_true",
        help="Deprecated alias for --mode ppo_train_step.",
    )
    parser.add_argument("--ppo-timesteps", type=int, default=40960)
    parser.add_argument(
        "--ppo-out",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "benchmarks" / "ppo_smoke_runs",
    )
    parser.add_argument("--csv-out", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON)
    return parser.parse_args()


def configure_device(args: argparse.Namespace) -> None:
    if args.device == "cpu":
        jax.config.update("jax_default_device", jax.devices("cpu")[0])
        return
    try:
        gpus = jax.devices("gpu")
    except RuntimeError:
        gpus = []
    if gpus:
        jax.config.update("jax_default_device", gpus[0])
    elif not args.allow_cpu:
        raise RuntimeError("JAX does not see a GPU. Pass --allow-cpu for CPU audit runs.")
    else:
        jax.config.update("jax_default_device", jax.devices("cpu")[0])


def main() -> None:
    args = parse_args()
    if args.ppo_smoke:
        args.mode = "ppo_train_step"
    configure_device(args)
    env_config = make_env_config(args)
    rows = []
    for num_envs in args.num_envs:
        if args.mode == "ppo_train_step":
            rows.append(benchmark_ppo_smoke(args, env_config, num_envs))
        else:
            rows.append(benchmark_env_rollout(args, env_config, num_envs))
        write_outputs(rows, args.csv_out, args.json_out)
        print(f"num_envs={num_envs} status={rows[-1]['status']}")
    print(f"wrote {args.csv_out}")
    print(f"wrote {args.json_out}")


if __name__ == "__main__":
    main()
