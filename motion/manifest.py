"""Manifest loading, path resolution, and hashing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from config import PROJECT_ROOT, read_reference_gait_list, relative_to_project_or_absolute


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file as a dictionary."""
    with resolve_path(path).open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def write_yaml(path: str | Path, data: dict[str, Any]) -> None:
    """Write a small stable YAML file."""
    resolve_path(path).write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=False),
        encoding="utf-8",
    )


def resolve_path(path: str | Path, base: Path | None = None) -> Path:
    """Resolve repo-root-relative paths, with manifest-relative fallback."""
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    if base is not None and (base / candidate).exists():
        return (base / candidate).resolve()
    if (PROJECT_ROOT / candidate).exists():
        return (PROJECT_ROOT / candidate).resolve()
    if base is not None:
        return (base / candidate).resolve()
    return (PROJECT_ROOT / candidate).resolve()


def file_sha256(path: str | Path) -> str:
    """Hash file contents with SHA-256."""
    digest = hashlib.sha256()
    with resolve_path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_json_hash(data: Any) -> str:
    """Hash JSON-serializable data with stable key ordering."""
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def manifest_hash(manifest: dict[str, Any]) -> str:
    """Return manifest hash after replacing auto values by stable text."""
    return stable_json_hash(manifest)


def load_motion_manifest(path: str | Path) -> dict[str, Any]:
    """Load and enrich a motion manifest with hashes and resolved clip entries."""
    manifest_path = resolve_path(path)
    manifest = load_yaml(manifest_path)
    base = manifest_path.parent

    motion_list = manifest.get("motion_list_source", {})
    if motion_list and motion_list.get("path"):
        list_path = resolve_path(motion_list["path"], base)
        motion_list["resolved_path"] = relative_to_project_or_absolute(list_path)
        motion_list["sha256"] = file_sha256(list_path)
        manifest["motion_list_source"] = motion_list

    clips = []
    for clip in manifest.get("clips", []):
        clip_copy = dict(clip)
        clip_path = resolve_path(clip_copy["path"], base)
        clip_copy["resolved_path"] = relative_to_project_or_absolute(clip_path)
        clip_copy["sha256"] = file_sha256(clip_path) if clip_path.exists() else None
        clips.append(clip_copy)
    manifest["clips"] = clips

    mapping_path = resolve_path(manifest["skeleton_mapping"]["path"], base)
    manifest["skeleton_mapping"] = {
        **manifest["skeleton_mapping"],
        "resolved_path": relative_to_project_or_absolute(mapping_path),
        "sha256": file_sha256(mapping_path),
    }
    feature_path = resolve_path(manifest["feature_config"]["path"], base)
    manifest["feature_config"] = {
        **manifest["feature_config"],
        "resolved_path": relative_to_project_or_absolute(feature_path),
        "sha256": file_sha256(feature_path),
    }
    xml_path = resolve_path(manifest["target"]["xml_path"], base)
    manifest["target"] = {
        **manifest["target"],
        "resolved_xml_path": relative_to_project_or_absolute(xml_path),
        "xml_sha256": file_sha256(xml_path),
    }
    manifest["manifest_path"] = relative_to_project_or_absolute(manifest_path)
    manifest["manifest_sha256"] = manifest_hash(manifest)
    return manifest


def manifest_from_txt(
    txt_path: str | Path,
    *,
    dataset_id: str,
    mapping_path: str,
    feature_config_path: str,
    xml_path: str,
) -> dict[str, Any]:
    """Create an initial structured manifest from a legacy one-path-per-line list."""
    paths = read_reference_gait_list(Path(txt_path))
    return {
        "schema_version": 1,
        "dataset_id": dataset_id,
        "source_format": "bvh",
        "motion_list_source": {"path": str(txt_path), "sha256": "auto"},
        "skeleton_mapping": {"path": mapping_path},
        "feature_config": {"path": feature_config_path},
        "target": {"xml_path": xml_path, "control_hz": 50},
        "preprocessing": {
            "normalize_heading": True,
            "remove_global_xy_for_features": True,
            "preserve_root_height": True,
            "resample_method": "linear_unwrap_angles",
            "cache_enabled": True,
        },
        "sampling": {
            "distribution": "uniform_by_clip",
            "window_length": 2,
            "frame_stride": 1,
        },
        "clips": [
            {
                "path": path,
                "enabled": True,
                "tags": ["walk"],
                "source": {
                    "dataset": "CMU",
                    "clip_id": "unknown",
                    "license_note": "unknown",
                },
            }
            for path in paths
        ],
    }
