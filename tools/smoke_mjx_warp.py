"""Opt-in MJX-Warp reset/step smoke; this script never starts training."""

from __future__ import annotations

import argparse
import json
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

from config import EnvConfig
from phase1_backends import backend_dependency_report, resolve_warp_capacities
from phase1_profiling import actual_physics_backend
from train import logged_stage, make_environment, wrap_biomechanics_training


def gpu_memory_mib() -> dict[str, int] | None:
    """Read a lightweight device-wide memory snapshot from nvidia-smi."""
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).splitlines()[0]
        used, total = [int(value.strip()) for value in raw.split(",")]
    except (FileNotFoundError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    return {"used_mib": used, "total_mib": total}


def block_state(state: Any) -> Any:
    """Synchronize the smoke at a deliberate stage boundary."""
    return jax.block_until_ready(state.reward)


def runtime_capacity_stats(data: Any) -> dict[str, Any]:
    """Read available MJX-Warp counters without assuming every release has them."""
    impl = getattr(data, "_impl", None)
    result: dict[str, Any] = {}
    for name in ("naconmax", "njmax", "nacon", "nefc"):
        value = getattr(impl, name, None)
        if value is None:
            result[name] = None
            continue
        array = np.asarray(jax.device_get(value))
        result[name] = array.tolist() if array.ndim else int(array)
        if array.size:
            result[f"{name}_max_observed"] = int(np.max(array))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--warp-naconmax", type=int)
    parser.add_argument("--warp-njmax", type=int)
    parser.add_argument(
        "--warp-graph-mode",
        choices=["warp", "warp_staged", "warp_staged_ex"],
        default="warp",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/profiling/mjx_warp_smoke.json"),
    )
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be at least 1")

    try:
        gpu = jax.devices("gpu")[0]
    except (RuntimeError, IndexError) as exc:
        raise SystemExit(
            "MJX-Warp smoke requires a JAX CUDA device; no CPU fallback is allowed."
        ) from exc
    jax.config.update("jax_default_device", gpu)

    plan = resolve_warp_capacities(
        args.num_envs,
        args.warp_naconmax,
        args.warp_njmax,
    )
    config = EnvConfig(
        physics_backend="mjx_warp",
        playground_impl="warp",
        warp_naconmax=args.warp_naconmax,
        warp_njmax=args.warp_njmax,
        warp_graph_mode=args.warp_graph_mode,
        command_profile="forward_slow",
        reference_gait="none",
        xml_path=(
            "generated_models/"
            "human_male_180cm_75kg_standard_trainfast_v16.xml"
        ),
        training_mode="phase1_amp_ppo",
    )
    report: dict[str, Any] = {
        "status": "STARTED",
        "training_started": False,
        "requested_backend": "mjx_warp",
        "device": str(gpu),
        "packages": backend_dependency_report(),
        "capacity_plan": plan.to_dict(),
        "graph_mode": args.warp_graph_mode,
        "physics_autodiff_used": False,
        "gpu_memory_before": gpu_memory_mib(),
    }

    started = time.perf_counter()
    with logged_stage("smoke_warp/make_environment"):
        env = make_environment(config, enable_erfi=False, num_envs=args.num_envs)
    report["make_environment_seconds"] = time.perf_counter() - started
    report["actual_backend"] = actual_physics_backend(env.mjx_model)
    if report["actual_backend"] != "mjx_warp":
        raise RuntimeError(
            f"backend mismatch: requested=mjx_warp actual={report['actual_backend']}"
        )
    wrapped = wrap_biomechanics_training(env, episode_length=20)
    keys = jax.random.split(jax.random.PRNGKey(args.seed), args.num_envs)

    reset_jit = jax.jit(wrapped.reset)
    reset_started = time.perf_counter()
    with logged_stage("smoke_warp/reset_compile_execute"):
        state = reset_jit(keys)
        block_state(state)
    report["reset_compile_execute_seconds"] = time.perf_counter() - reset_started

    action = jnp.zeros((args.num_envs, env.action_size), dtype=jnp.float32)
    step_jit = jax.jit(wrapped.step)
    execute_started = time.perf_counter()
    rewards = []
    dones = []
    with logged_stage("smoke_warp/step_compile_execute"):
        for _ in range(args.steps):
            state = step_jit(state, action)
            block_state(state)
            rewards.append(np.asarray(jax.device_get(state.reward)))
            dones.append(np.asarray(jax.device_get(state.done)))
    report["step_compile_execute_seconds"] = time.perf_counter() - execute_started

    qpos = np.asarray(jax.device_get(state.data.qpos))
    qvel = np.asarray(jax.device_get(state.data.qvel))
    reward_array = np.asarray(rewards)
    capacity_stats = runtime_capacity_stats(state.data)
    nacon_observed = capacity_stats.get("nacon_max_observed")
    nefc_observed = capacity_stats.get("nefc_max_observed")
    capacity_pressure = bool(
        (nacon_observed is not None and nacon_observed >= plan.naconmax)
        or (nefc_observed is not None and nefc_observed >= plan.njmax)
    )
    report.update(
        {
            "qpos_shape": list(qpos.shape),
            "qvel_shape": list(qvel.shape),
            "qpos_finite": bool(np.isfinite(qpos).all()),
            "qvel_finite": bool(np.isfinite(qvel).all()),
            "reward_finite": bool(np.isfinite(reward_array).all()),
            "reward_min": float(np.min(reward_array)),
            "reward_max": float(np.max(reward_array)),
            "done_count": int(np.sum(dones)),
            "runtime_capacities": capacity_stats,
            "capacity_pressure_detected": capacity_pressure,
            "gpu_memory_after": gpu_memory_mib(),
        }
    )
    finite = (
        report["qpos_finite"]
        and report["qvel_finite"]
        and report["reward_finite"]
    )
    if not finite:
        report["status"] = "FAIL_NONFINITE"
    elif capacity_pressure:
        report["status"] = "FAIL_CAPACITY_PRESSURE"
    else:
        report["status"] = "PASS"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
