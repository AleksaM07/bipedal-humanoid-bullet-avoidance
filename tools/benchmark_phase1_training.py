"""Opt-in real Phase 1 trainer environment-count benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROFILE_DIR = PROJECT_ROOT / "artifacts" / "profiling"


def latest_profile_since(started_epoch: float) -> dict | None:
    """Load the profile emitted by the benchmarked subprocess, if any."""
    candidates = [
        path
        for path in PROFILE_DIR.glob("phase1_amp_*.json")
        if path.stat().st_mtime >= started_epoch
    ]
    if not candidates:
        return None
    path = max(candidates, key=lambda item: item.stat().st_mtime)
    return json.loads(path.read_text(encoding="utf-8"))


def peak_reported_vram_mib(profile: dict | None) -> int | None:
    """Return the largest nvidia-smi used-memory snapshot in a profile."""
    if profile is None:
        return None
    values: list[int] = []
    snapshots = [profile.get("hardware", {}).get("gpu_memory")]
    snapshots.extend(stage.get("gpu_memory") for stage in profile.get("stage_timings", []))
    for snapshot in snapshots:
        for device in (snapshot or {}).get("devices", []):
            used = device.get("memory_used_mib")
            if used is not None:
                values.append(int(used))
    return max(values) if values else None


def logged_stage_seconds(log_text: str, stage: str) -> float | None:
    """Sum repeated environment-construction stage durations from logs."""
    pattern = re.compile(
        rf"phase1 stage done \| stage={re.escape(stage)} .*?"
        r"duration_seconds=([0-9.]+)"
    )
    values = [float(value) for value in pattern.findall(log_text)]
    return sum(values) if values else None


def command_for(
    num_envs: int,
    mode: str,
    backend: str,
    output: Path,
    updates: int,
    unroll_length: int,
    warp_naconmax: int | None,
    warp_njmax: int | None,
    warp_graph_mode: str,
) -> list[str]:
    preset = {
        "amp": "phase1_amp_bootstrap_v16",
        "curriculum": "phase1_locomotion_curriculum_v16",
        "goal": "phase1_goal_locomotion_v16",
    }[mode]
    command = [
        sys.executable,
        "train.py",
        "--preset",
        preset,
        "--device",
        "gpu",
        "--physics-backend",
        backend,
        "--num-envs",
        str(num_envs),
        "--batch-size",
        str(num_envs),
        "--timesteps",
        str(num_envs * unroll_length * updates),
        "--num-evals",
        "0",
        "--episode-length",
        "20",
        "--unroll-length",
        str(unroll_length),
        "--num-minibatches",
        "1",
        "--updates-per-batch",
        "1",
        "--profile-training",
        "--no-checkpoints",
        "--out",
        str(output),
    ]
    if backend == "mjx_warp":
        command.extend(["--warp-graph-mode", warp_graph_mode])
        if warp_naconmax is not None:
            command.extend(["--warp-naconmax", str(warp_naconmax)])
        if warp_njmax is not None:
            command.extend(["--warp-njmax", str(warp_njmax)])
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", default="128,256,512,1024")
    parser.add_argument("--physics-backends", default="mjx_jax,mjx_warp")
    parser.add_argument(
        "--physics-backend",
        action="append",
        choices=["mjx_jax", "mjx_warp"],
        help="Benchmark one backend; repeat to request both.",
    )
    parser.add_argument("--warp-naconmax", type=int)
    parser.add_argument("--warp-njmax", type=int)
    parser.add_argument(
        "--warp-graph-mode",
        choices=["warp", "warp_staged", "warp_staged_ex"],
        default="warp",
    )
    parser.add_argument("--mode", choices=["amp", "curriculum", "goal"], default="goal")
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument("--unroll-length", type=int, default=5)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/benchmarks/phase1_production"),
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    counts = [int(value) for value in args.num_envs.split(",")]
    backends = args.physics_backend or [
        value.strip() for value in args.physics_backends.split(",")
    ]
    rows = []
    for backend in backends:
        for count in counts:
            run_output = args.output / backend / str(count)
            command = command_for(
                count,
                args.mode,
                backend,
                run_output,
                args.updates,
                args.unroll_length,
                args.warp_naconmax,
                args.warp_njmax,
                args.warp_graph_mode,
            )
            print(subprocess.list2cmdline(command))
            if not args.execute:
                continue
            started = time.perf_counter()
            started_epoch = time.time()
            result = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                text=True,
                capture_output=True,
            )
            elapsed = time.perf_counter() - started
            profile = latest_profile_since(started_epoch)
            combined = f"{result.stdout}\n{result.stderr}"
            oom = (
                "out of memory" in combined.lower()
                or "resource_exhausted" in combined.lower()
            )
            backend_unavailable = (
                "unavailable or incompatible" in combined.lower()
                or "warp-lang is not installed" in combined.lower()
            )
            updates = []
            metric_files = list(run_output.rglob("training_metrics.jsonl"))
            if metric_files:
                metric_file = max(
                    metric_files,
                    key=lambda path: path.stat().st_mtime,
                )
                updates = [
                    json.loads(line)
                    for line in metric_file.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            first = updates[0] if updates else {}
            steady = updates[-1] if len(updates) > 1 else {}
            stages = {
                stage["stage"]: stage.get("duration_seconds")
                for stage in (profile or {}).get("stage_timings", [])
            }
            rows.append(
                {
                    "num_envs": count,
                    "backend": backend,
                    "warp_naconmax": (
                        args.warp_naconmax
                        if args.warp_naconmax is not None
                        else 8 * count
                        if backend == "mjx_warp"
                        else None
                    ),
                    "warp_njmax": (
                        args.warp_njmax or 64
                        if backend == "mjx_warp"
                        else None
                    ),
                    "warp_graph_mode": (
                        args.warp_graph_mode if backend == "mjx_warp" else None
                    ),
                    "mode": args.mode,
                    "exit_code": result.returncode,
                    "wall_clock_seconds": elapsed,
                    "first_update_wall_clock_seconds": first.get(
                        "timing/update_seconds"
                    ),
                    "steady_update_wall_clock_seconds": steady.get(
                        "timing/update_seconds"
                    ),
                    "steady_rollout_seconds": steady.get("timing/rollout_seconds"),
                    "steady_ppo_seconds": steady.get("timing/ppo_seconds"),
                    "steady_amp_seconds": steady.get("timing/amp_seconds"),
                    "env_reset_allocation_seconds": stages.get("env/reset_batch"),
                    "model_conversion_seconds": logged_stage_seconds(
                        combined,
                        "env/convert_model_to_backend",
                    ),
                    "host_model_build_seconds": logged_stage_seconds(
                        combined,
                        "env/build_mujoco_model",
                    ),
                    "rollout_compile_seconds": stages.get("compile/rollout"),
                    "first_rollout_seconds": stages.get("execution/rollout"),
                    "peak_reported_vram_mib": peak_reported_vram_mib(profile),
                    "transitions_per_second": steady.get(
                        "throughput/transitions_per_second"
                    ),
                    "oom": oom,
                    "backend_unavailable": backend_unavailable,
                    "memory_warning": "failed to allocate" in combined.lower(),
                    "status": (
                        "OOM"
                        if oom
                        else "UNAVAILABLE"
                        if backend_unavailable
                        else "PASS"
                        if result.returncode == 0
                        else "FAIL"
                    ),
                }
            )
            if oom or backend_unavailable:
                break
    if not args.execute:
        print("dry_run=true; pass --execute to run the benchmark")
        return
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "benchmark.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if rows:
        with (args.output / "benchmark.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
