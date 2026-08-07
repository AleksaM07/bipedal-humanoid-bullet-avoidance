"""Content-addressed cache helpers for processed motion datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from config import PROJECT_ROOT
from motion.manifest import stable_json_hash
from motion.types import PIPELINE_SCHEMA_VERSION, PREPROCESSING_VERSION


def cache_key(
    *,
    manifest: dict[str, Any],
    mapping: dict[str, Any],
    feature_layout: dict[str, Any],
) -> str:
    """Build a content-addressed cache key."""
    payload = {
        "pipeline_schema_version": PIPELINE_SCHEMA_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "manifest_sha256": manifest.get("manifest_sha256"),
        "mapping_sha256": manifest.get("skeleton_mapping", {}).get("sha256"),
        "feature_sha256": manifest.get("feature_config", {}).get("sha256"),
        "xml_sha256": manifest.get("target", {}).get("xml_sha256"),
        "clip_sha256": [clip.get("sha256") for clip in manifest.get("clips", [])],
        "mapping": mapping,
        "feature_layout": feature_layout,
        "preprocessing": manifest.get("preprocessing", {}),
    }
    return stable_json_hash(payload)[:32]


def cache_dir_for_key(key: str, root: str | Path | None = None) -> Path:
    """Return cache directory for one key."""
    base = Path(root) if root is not None else PROJECT_ROOT / "artifacts" / "motion_cache"
    return base / key


def metadata_path(cache_dir: Path) -> Path:
    return cache_dir / "metadata.json"


def is_cache_hit(cache_dir: Path, key: str) -> bool:
    """Return True if cache metadata exists and matches the key."""
    path = metadata_path(cache_dir)
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return data.get("cache_key") == key and (cache_dir / "processed_dataset.npz").exists()


def write_cache_metadata(cache_dir: Path, metadata: dict[str, Any]) -> None:
    """Write cache metadata."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    metadata_path(cache_dir).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
