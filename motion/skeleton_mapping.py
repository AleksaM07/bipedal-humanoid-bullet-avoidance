"""Explicit source-to-target skeleton mapping helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from motion.bvh_loader import channel_values
from motion.manifest import load_yaml, resolve_path
from motion.types import ParsedBvhClip


def load_mapping(path: str | Path) -> dict[str, Any]:
    """Load an explicit mapping YAML."""
    return load_yaml(resolve_path(path))


def enabled_target_mappings(mapping: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten enabled target joint mappings."""
    rows: list[dict[str, Any]] = []
    for source in mapping.get("joint_mappings", []):
        for target in source.get("target_joints", []):
            row = {
                "source_joint": source["source_joint"],
                "source_channels": source.get("source_channels", []),
                **target,
            }
            if row.get("enabled", False):
                rows.append(row)
    return rows


def mapping_summary(mapping: dict[str, Any]) -> dict[str, Any]:
    """Return counts by mapping status."""
    counts: dict[str, int] = {}
    for source in mapping.get("joint_mappings", []):
        for target in source.get("target_joints", []):
            status = target.get("status", "unknown")
            counts[status] = counts.get(status, 0) + 1
    for ignored in mapping.get("ignored_joints", []):
        status = ignored.get("status", "ignored_for_phase1")
        counts[status] = counts.get(status, 0) + 1
    return {
        "mapping_id": mapping.get("mapping_id"),
        "status_counts": counts,
        "enabled_targets": [row["name"] for row in enabled_target_mappings(mapping)],
        "ignored_joints": mapping.get("ignored_joints", []),
    }


def validate_required_mapping(mapping: dict[str, Any], required_targets: set[str]) -> None:
    """Raise if an enabled required target is missing."""
    present = {row["name"] for row in enabled_target_mappings(mapping)}
    missing = sorted(required_targets - present)
    if missing:
        raise ValueError(f"Missing required enabled motion mappings: {missing}")


def apply_axis_mapping(clip: ParsedBvhClip, row: dict[str, Any]) -> np.ndarray:
    """Apply sign/scale/offset transform to one source channel."""
    degrees = channel_values(clip, row["source_joint"], row["source_axis"])
    offset = row.get("offset", "none")
    if offset == "centered_mean":
        radians = np.deg2rad(degrees - float(np.mean(degrees)))
    elif offset == "positive_flexion_p05":
        baseline = float(np.percentile(degrees, 5.0))
        radians = np.deg2rad(np.maximum(degrees - baseline, 0.0))
    elif offset in {"none", None}:
        radians = np.deg2rad(degrees)
    else:
        radians = np.deg2rad(degrees - float(offset))
    return (
        float(row.get("sign", 1.0))
        * float(row.get("scale", 1.0))
        * radians
    ).astype(np.float32)
