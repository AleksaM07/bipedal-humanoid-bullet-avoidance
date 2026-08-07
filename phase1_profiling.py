"""Low-overhead profiling and backend diagnostics for Phase 1 training."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

import jax


LogFunction = Callable[[str], None]


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def synchronize_tree(value: Any) -> Any:
    """Block until all JAX leaves in a pytree are ready."""
    return jax.tree_util.tree_map(
        lambda leaf: leaf.block_until_ready()
        if hasattr(leaf, "block_until_ready")
        else leaf,
        value,
    )


def query_gpu_memory() -> dict[str, Any]:
    """Return best-effort NVIDIA memory information without changing state."""
    command = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return {"available": False}
    rows = []
    for line in result.stdout.splitlines():
        values = [value.strip() for value in line.split(",")]
        if len(values) != 4:
            continue
        rows.append(
            {
                "name": values[0],
                "memory_total_mib": int(values[1]),
                "memory_used_mib": int(values[2]),
                "memory_free_mib": int(values[3]),
            }
        )
    return {"available": bool(rows), "devices": rows}


def software_hardware_report() -> dict[str, Any]:
    """Collect reproducible software, device, allocator, and GPU metadata."""
    package_names = (
        "jax",
        "jaxlib",
        "mujoco",
        "mujoco-mjx",
        "warp-lang",
        "mujoco-warp",
        "brax",
        "mujoco-playground",
    )
    versions = {name: _package_version(name) for name in package_names}
    return {
        "platform": platform.platform(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "software_versions": versions,
        "jax_default_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
        "xla_allocator_environment": {
            name: os.environ.get(name)
            for name in (
                "XLA_PYTHON_CLIENT_PREALLOCATE",
                "XLA_PYTHON_CLIENT_MEM_FRACTION",
                "XLA_PYTHON_CLIENT_ALLOCATOR",
            )
        },
        "gpu_memory": query_gpu_memory(),
    }


def actual_physics_backend(model: Any) -> str:
    """Identify the MuJoCo implementation from the converted model itself."""
    impl = getattr(model, "impl", None)
    text = str(impl).lower()
    if "warp" in text:
        return "mjx_warp"
    if "jax" in text:
        return "mjx_jax"
    if "cpp" in text or "cpu" in text:
        return "mujoco_cpu"
    implementation = getattr(model, "_impl", None)
    implementation_name = type(implementation).__name__.lower()
    if "warp" in implementation_name:
        return "mjx_warp"
    if "jax" in implementation_name:
        return "mjx_jax"
    if "cpp" in implementation_name:
        return "mujoco_cpu"
    return "UNKNOWN_BACKEND"


@dataclass
class StageTiming:
    """One measured Phase 1 operation."""

    stage: str
    start_timestamp: str
    end_timestamp: str
    duration_seconds: float
    update_index: int | None
    transition_count: int
    status: str
    gpu_memory: dict[str, Any] | None = None


@dataclass
class Phase1Profiler:
    """Structured profiler with periodic heartbeats and compile diagnostics."""

    output_dir: Path
    log: LogFunction
    profile_training: bool = False
    heartbeat_seconds: float = 30.0
    config: dict[str, Any] = field(default_factory=dict)
    backend: dict[str, Any] = field(default_factory=dict)
    hardware: dict[str, Any] = field(default_factory=dict)
    stages: list[StageTiming] = field(default_factory=list)
    observations: dict[str, Any] = field(default_factory=dict)
    _signatures: dict[str, set[str]] = field(default_factory=dict, init=False)
    _unexpected_recompiles: int = field(default=0, init=False)
    _started: float = field(default_factory=time.perf_counter, init=False)
    _started_timestamp: str = field(default_factory=_utc_timestamp, init=False)

    def record_compile_signature(self, kernel: str, signature: str) -> bool:
        """Record a static signature and return whether it is a new compile."""
        signatures = self._signatures.setdefault(kernel, set())
        is_new = signature not in signatures
        if is_new:
            if signatures:
                self._unexpected_recompiles += 1
            signatures.add(signature)
            self.log(
                f"phase1 compile | kernel={kernel} | compile_count={len(signatures)} "
                f"| signature={signature}"
            )
        return is_new

    @contextmanager
    def stage(
        self,
        name: str,
        *,
        update_index: int | None = None,
        transition_count: int = 0,
        synchronize_result: bool = False,
        capture_memory: bool = False,
    ) -> Iterator[Callable[[Any], None]]:
        """Measure a stage and emit heartbeats until it completes."""
        started = time.perf_counter()
        start_timestamp = _utc_timestamp()
        stop = threading.Event()
        result_holder: list[Any] = []

        def set_result(value: Any) -> None:
            result_holder[:] = [value]

        self.log(
            f"phase1 stage start | stage={name} | timestamp={start_timestamp} "
            f"| update_index={update_index} | transitions={transition_count}"
        )

        def heartbeat() -> None:
            while not stop.wait(self.heartbeat_seconds):
                elapsed = time.perf_counter() - started
                self.log(
                    f"[phase1_amp.train] stage={name} elapsed={elapsed:.1f}s "
                    "still_running=true"
                )

        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
        status = "ok"
        try:
            yield set_result
            if self.profile_training and synchronize_result and result_holder:
                synchronize_tree(result_holder[0])
        except Exception:
            status = "error"
            raise
        finally:
            stop.set()
            thread.join(timeout=1.0)
            ended = time.perf_counter()
            end_timestamp = _utc_timestamp()
            memory = query_gpu_memory() if capture_memory else None
            timing = StageTiming(
                stage=name,
                start_timestamp=start_timestamp,
                end_timestamp=end_timestamp,
                duration_seconds=ended - started,
                update_index=update_index,
                transition_count=transition_count,
                status=status,
                gpu_memory=memory,
            )
            self.stages.append(timing)
            self.log(
                f"phase1 stage done | stage={name} | timestamp={end_timestamp} "
                f"| duration_seconds={timing.duration_seconds:.3f} "
                f"| update_index={update_index} | transitions={transition_count} "
                f"| status={status}"
            )

    def finish(self, extra: dict[str, Any] | None = None) -> tuple[Path, Path]:
        """Write JSON and Markdown profiling artifacts."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = self.output_dir / f"phase1_amp_{timestamp}"
        compile_counts = {
            f"{kernel}_compile_count": len(signatures)
            for kernel, signatures in sorted(self._signatures.items())
        }
        compile_counts.update(
            {
                "env_step_compile_count": len(
                    self._signatures.get("rollout", set())
                ),
                "amp_update_compile_count": len(
                    self._signatures.get("discriminator_update", set())
                ),
                "ppo_update_compile_count": len(
                    self._signatures.get("ppo_update", set())
                ),
                "rollout_compile_count": len(
                    self._signatures.get("rollout", set())
                ),
            }
        )
        compile_timings = {
            stage.stage.removeprefix("compile/"): stage.duration_seconds
            for stage in self.stages
            if stage.stage.startswith("compile/") and stage.status == "ok"
        }
        payload = {
            "started_timestamp": self._started_timestamp,
            "ended_timestamp": _utc_timestamp(),
            "wall_clock_seconds": time.perf_counter() - self._started,
            "backend": self.backend,
            "hardware": self.hardware,
            "config": self.config,
            "stage_timings": [asdict(stage) for stage in self.stages],
            "compile_observations": {
                **compile_counts,
                "compile_timings_seconds": compile_timings,
                "unexpected_recompile_count": self._unexpected_recompiles,
            },
            "observations": {**self.observations, **(extra or {})},
        }
        json_path = stem.with_suffix(".json")
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        lines = [
            "# Phase 1 AMP profile",
            "",
            f"- Backend: `{self.backend.get('actual', 'UNKNOWN_BACKEND')}`",
            f"- Wall clock: `{payload['wall_clock_seconds']:.3f}s`",
            f"- Unexpected recompiles: `{self._unexpected_recompiles}`",
            "",
            "| Stage | Update | Transitions | Seconds | Status |",
            "|---|---:|---:|---:|---|",
        ]
        for stage in self.stages:
            lines.append(
                f"| `{stage.stage}` | {stage.update_index} | "
                f"{stage.transition_count} | {stage.duration_seconds:.3f} | "
                f"{stage.status} |"
            )
        md_path = stem.with_suffix(".md")
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.log(f"phase1 profile written | json={json_path} | markdown={md_path}")
        return json_path, md_path
