"""Feature layout and extraction for motion/policy states."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from motion.manifest import load_yaml, resolve_path


def build_feature_layout(feature_config: dict[str, Any]) -> dict[str, Any]:
    """Build machine-readable feature index ranges."""
    ranges: dict[str, dict[str, int]] = {}
    cursor = 0

    def add_group(name: str, size: int) -> None:
        nonlocal cursor
        if size <= 0:
            ranges[name] = {"start": cursor, "end": cursor, "size": 0}
            return
        ranges[name] = {"start": cursor, "end": cursor + size, "size": size}
        cursor += size

    groups = feature_config.get("groups", {})
    add_group("root_height", 1 if groups.get("root_height", {}).get("enabled", True) else 0)
    add_group("root_linear_velocity", 3 if groups.get("root_linear_velocity", {}).get("enabled", True) else 0)
    add_group("root_angular_velocity", 3 if groups.get("root_angular_velocity", {}).get("enabled", True) else 0)
    joint_names = groups.get("joint_positions", {}).get("joints", [])
    velocity_joint_names = groups.get("joint_velocities", {}).get("joints", joint_names)
    add_group("joint_positions", len(joint_names))
    add_group("joint_velocities", len(velocity_joint_names))
    add_group("body_positions", 0)
    add_group("body_velocities", 0)
    add_group("contacts_optional", 0)
    return {
        "schema_version": int(feature_config.get("schema_version", 1)),
        "feature_config_id": feature_config.get("feature_config_id", "unknown"),
        "frame": feature_config.get("frame", "heading_local"),
        "units": feature_config.get("units", {}),
        "groups": ranges,
        "feature_dim": cursor,
        "selected_joint_names": list(joint_names),
        "selected_joint_velocity_names": list(velocity_joint_names),
    }


def load_feature_layout(path: str | Path) -> dict[str, Any]:
    """Load a feature config YAML and return the computed layout."""
    return build_feature_layout(load_yaml(resolve_path(path)))


def extract_motion_features(motion_state: Any, feature_config: dict[str, Any]) -> jnp.ndarray:
    """Extract Phase 1 AMP features from a processed motion state."""
    del feature_config
    if isinstance(motion_state, dict):
        return jnp.asarray(motion_state["features"])
    return jnp.asarray(motion_state.features)


def extract_policy_motion_features(env_state: Any, feature_config: dict[str, Any]) -> jnp.ndarray:
    """Extract policy-state features in the same order as processed motion clips."""
    layout = feature_config if "groups" in feature_config else build_feature_layout(feature_config)
    selected_indices = layout.get("selected_joint_indices")
    selected_count = len(layout.get("selected_joint_names", []))
    qpos = jnp.asarray(env_state.pipeline_state.qpos if hasattr(env_state, "pipeline_state") else env_state["qpos"])
    qvel = jnp.asarray(env_state.pipeline_state.qvel if hasattr(env_state, "pipeline_state") else env_state["qvel"])
    root_height = qpos[..., 2:3]
    root_linear_velocity = qvel[..., :3]
    root_angular_velocity = qvel[..., 3:6]
    if selected_indices is None:
        joint_positions = qpos[..., 7 : 7 + selected_count]
        joint_velocities = qvel[..., 6 : 6 + selected_count]
    else:
        indices = jnp.asarray(selected_indices, dtype=jnp.int32)
        joint_positions = jnp.take(qpos[..., 7 : 7 + 18], indices, axis=-1)
        joint_velocities = jnp.take(qvel[..., 6 : 6 + 18], indices, axis=-1)
    return jnp.concatenate(
        [
            root_height,
            root_linear_velocity,
            root_angular_velocity,
            joint_positions,
            joint_velocities,
        ],
        axis=-1,
    )


def write_feature_layout(path: str | Path, layout: dict[str, Any]) -> None:
    """Write feature layout as JSON."""
    import json

    Path(path).write_text(json.dumps(layout, indent=2), encoding="utf-8")


def feature_invariance_check(features_a: np.ndarray, features_b: np.ndarray, atol: float = 1e-5) -> bool:
    """Return True when two feature arrays match within tolerance."""
    return bool(np.allclose(features_a, features_b, atol=atol, rtol=0.0))
