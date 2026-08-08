"""Run manifest and checkpoint compatibility helpers for Phase 1."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import jax
import mujoco

from config import PROJECT_ROOT, relative_to_project_or_absolute, resolve_project_path


RUN_MANIFEST_SCHEMA_VERSION = 1


def sha256_file(path: Path) -> str:
    """Hash a file by content."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    """Hash a JSON-serializable value with stable key ordering."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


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


def git_dirty() -> bool | None:
    status = run_text(["git", "status", "--porcelain"])
    if status is None:
        return None
    return bool(status)


def gpu_info() -> dict[str, Any]:
    raw = run_text(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    if raw is None:
        return {"gpu_name": None, "gpu_total_memory": None}
    first = raw.splitlines()[0]
    parts = [part.strip() for part in first.split(",")]
    if len(parts) < 2:
        return {"gpu_name": first.strip(), "gpu_total_memory": None}
    try:
        total_memory = int(parts[1])
    except ValueError:
        total_memory = None
    return {"gpu_name": parts[0], "gpu_total_memory": total_memory}


def resolve_motion_inputs(reference_gait_file: str | list[str] | None) -> list[Path]:
    """Resolve motion inputs after config expansion."""
    if reference_gait_file is None:
        return []
    if isinstance(reference_gait_file, str):
        paths = [path for path in reference_gait_file.split(";") if path.strip()]
    else:
        paths = [str(path) for path in reference_gait_file]
    return [resolve_project_path(path) for path in paths]


def motion_hashes(reference_gait_file: str | list[str] | None) -> dict[str, Any]:
    paths = resolve_motion_inputs(reference_gait_file)
    if not paths:
        return {
            "motion_input_paths": None,
            "motion_input_sha256": None,
            "motion_clip_sha256": None,
        }
    clip_hashes = {
        relative_to_project_or_absolute(path): sha256_file(path) for path in paths
    }
    list_payload = "\n".join(
        f"{path}\t{digest}" for path, digest in sorted(clip_hashes.items())
    )
    return {
        "motion_input_paths": list(clip_hashes),
        "motion_input_sha256": hashlib.sha256(
            list_payload.encode("utf-8")
        ).hexdigest(),
        "motion_clip_sha256": clip_hashes,
    }


def observation_sizes(obs: Any) -> dict[str, int | None]:
    if isinstance(obs, dict):
        actor = obs.get("state")
        critic = obs.get("privileged_state")
        return {
            "actor_observation_size": None if actor is None else int(actor.shape[-1]),
            "critic_observation_size": None if critic is None else int(critic.shape[-1]),
        }
    return {
        "actor_observation_size": int(obs.shape[-1]),
        "critic_observation_size": None,
    }


def make_run_manifest(
    *,
    env: Any,
    env_config: Any,
    train_config: Any,
    rl_config: Any,
    cli_command: list[str],
    checkpoint_parent: str | None,
    resolved_config: dict[str, Any],
    seed: int,
    reset_env: bool = True,
) -> dict[str, Any]:
    """Build a run manifest from resolved env/config/hardware state."""
    model = env.mj_model
    xml_path = Path(env.xml_path).resolve()
    if reset_env:
        sample_state = env.reset(jax.random.PRNGKey(seed))
        sizes = observation_sizes(sample_state.obs)
    else:
        # MJX-Warp: avoid eager forward before the first compiled batched reset.
        sizes = env.observation_dim_sizes()
    gpu = gpu_info()
    manifest = {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "full_cli_command": " ".join(cli_command),
        "resolved_config": resolved_config,
        "resolved_config_sha256": sha256_json(resolved_config),
        "seed": seed,
        "physics_backend": env_config.physics_backend,
        "physics_backend_impl": env_config.playground_impl,
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "jax_version": jax.__version__,
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
        "gpu_name": gpu["gpu_name"],
        "gpu_total_memory": gpu["gpu_total_memory"],
        "xml_path": relative_to_project_or_absolute(xml_path),
        "xml_sha256": sha256_file(xml_path),
        **motion_hashes(env_config.reference_gait_file),
        "action_size": int(env.action_size),
        **sizes,
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "control_hz": 1.0 / float(env.dt),
        "physics_hz": 1.0 / float(env._sim_dt),
        "num_envs": int(rl_config.num_envs),
        "num_eval_envs": int(rl_config.get("num_eval_envs", 0)),
        "batch_size": int(rl_config.batch_size),
        "unroll_length": int(rl_config.unroll_length),
        "discount": float(rl_config.discounting),
        "gae_lambda": float(rl_config.gae_lambda),
        "checkpoint_parent": checkpoint_parent,
        "status": "created",
    }
    return manifest


def write_run_manifest(run_dir: Path, manifest: dict[str, Any]) -> None:
    (run_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )


def update_manifest_status(
    run_dir: Path,
    *,
    status: str,
    final_reward: float | None = None,
    best_reward: float | None = None,
    error: str | None = None,
) -> None:
    path = run_dir / "run_manifest.json"
    if not path.exists():
        return
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["status"] = status
    manifest["completed_timestamp"] = datetime.now(timezone.utc).isoformat()
    manifest["final_reward"] = final_reward
    manifest["best_reward"] = best_reward
    if error is not None:
        manifest["error"] = error
    write_run_manifest(run_dir, manifest)


def find_manifest_for_checkpoint(checkpoint_path: Path) -> Path | None:
    for path in (checkpoint_path, *checkpoint_path.parents):
        candidate = path / "run_manifest.json"
        if candidate.exists():
            return candidate
    return None


def load_checkpoint_network_metadata(checkpoint_path: Path) -> dict[str, Any] | None:
    for name in ("ppo_network_config.json", "config.json"):
        path = checkpoint_path / name
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if "action_size" in data and "observation_size" in data:
                return data
    return None


def checkpoint_actor_critic_sizes(metadata: dict[str, Any]) -> dict[str, int | None]:
    obs = metadata.get("observation_size", {})
    if isinstance(obs, dict) and "state" in obs:
        actor_shape = obs.get("state", {}).get("shape")
        critic_shape = obs.get("privileged_state", {}).get("shape")
        return {
            "actor_observation_size": None if not actor_shape else int(actor_shape[0]),
            "critic_observation_size": None if not critic_shape else int(critic_shape[0]),
        }
    if isinstance(obs, dict) and "shape" in obs:
        shape = obs.get("shape")
        return {
            "actor_observation_size": None if not shape else int(shape[0]),
            "critic_observation_size": None,
        }
    if isinstance(obs, list):
        return {"actor_observation_size": int(obs[0]), "critic_observation_size": None}
    return {"actor_observation_size": None, "critic_observation_size": None}


def validate_resume_compatibility(
    *,
    restore_checkpoint: Path | None,
    current_manifest: dict[str, Any],
    allow_xml_hash_mismatch: bool,
) -> list[str]:
    """Validate resume compatibility and return warnings."""
    if restore_checkpoint is None:
        return []

    warnings: list[str] = []
    manifest_path = find_manifest_for_checkpoint(restore_checkpoint)
    if manifest_path is None:
        warnings.append(
            "legacy checkpoint has no run_manifest.json; full compatibility "
            "is not verifiable, falling back to checkpoint shape metadata"
        )
    else:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        previous_backend = previous.get("physics_backend")
        current_backend = current_manifest.get("physics_backend")
        backend_metadata_missing = previous_backend is None
        if not backend_metadata_missing and previous_backend != current_backend:
            raise ValueError(
                "Resume physics backend mismatch: "
                f"checkpoint={previous_backend} current={current_backend}. "
                "No cross-backend resume override is supported."
            )
        compatibility_keys = (
            "action_size",
            "actor_observation_size",
            "critic_observation_size",
            "nq",
            "nv",
            "nu",
        )
        for key in compatibility_keys:
            if previous.get(key) != current_manifest.get(key):
                raise ValueError(
                    f"Resume compatibility failed for {key}: "
                    f"checkpoint={previous.get(key)} current={current_manifest.get(key)}"
                )
        if previous.get("xml_sha256") != current_manifest.get("xml_sha256"):
            message = (
                "Resume XML hash mismatch: "
                f"checkpoint={previous.get('xml_sha256')} "
                f"current={current_manifest.get('xml_sha256')}. "
                "Pass --allow-xml-hash-mismatch to continue."
            )
            if not allow_xml_hash_mismatch:
                raise ValueError(message)
            warnings.append(message)
        if backend_metadata_missing:
            warnings.append(
                "checkpoint manifest predates physics_backend metadata; "
                "backend compatibility is not verifiable"
            )
        return warnings

    metadata = load_checkpoint_network_metadata(restore_checkpoint)
    if metadata is None:
        warnings.append("checkpoint network metadata not found; shape fallback skipped")
        return warnings
    sizes = checkpoint_actor_critic_sizes(metadata)
    expected = {
        "action_size": metadata.get("action_size"),
        "actor_observation_size": sizes["actor_observation_size"],
        "critic_observation_size": sizes["critic_observation_size"],
    }
    for key, value in expected.items():
        if value is None:
            continue
        if int(value) != int(current_manifest[key]):
            raise ValueError(
                f"Resume compatibility failed for {key}: "
                f"checkpoint={value} current={current_manifest[key]}"
            )
    return warnings
