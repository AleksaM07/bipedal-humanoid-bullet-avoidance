"""Build, save, and load Phase 1 motion datasets."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from config import PROJECT_ROOT, relative_to_project_or_absolute
from motion.cache import cache_dir_for_key, cache_key, is_cache_hit, write_cache_metadata
from motion.features import load_feature_layout
from motion.manifest import load_motion_manifest, load_yaml, resolve_path
from motion.retargeting import load_target_model_info, retarget_clip
from motion.skeleton_mapping import load_mapping, mapping_summary, validate_required_mapping
from motion.types import MotionDataset
from motion.validation import validate_processed_clip

REQUIRED_PHASE1_TARGETS = {
    "left_hip_x",
    "right_hip_x",
    "left_knee_z",
    "right_knee_z",
    "left_ankle_y",
    "right_ankle_y",
}


def pad_array(arrays: list[np.ndarray], fill_value: float = 0.0) -> np.ndarray:
    """Pad clip arrays to a dense static-shape batch."""
    max_frames = max(array.shape[0] for array in arrays)
    trailing = arrays[0].shape[1:]
    out = np.full((len(arrays), max_frames, *trailing), fill_value, dtype=arrays[0].dtype)
    for index, array in enumerate(arrays):
        out[index, : array.shape[0]] = array
        if array.shape[0] < max_frames:
            out[index, array.shape[0] :] = array[-1]
    return out


def build_sampling_distribution(
    frame_counts: np.ndarray,
    clip_paths: list[str],
    distribution: str,
) -> dict[str, Any]:
    """Return expected sampling probability per clip."""
    if distribution == "uniform_by_frame":
        probs = frame_counts.astype(np.float64) / float(np.sum(frame_counts))
    else:
        probs = np.ones(len(frame_counts), dtype=np.float64) / float(len(frame_counts))
    return {
        "distribution": distribution,
        "clips": [
            {"clip": clip_paths[i], "probability": float(probs[i])}
            for i in range(len(clip_paths))
        ],
    }


def build_motion_dataset(
    manifest_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    force_rebuild: bool = False,
    no_cache: bool = False,
    strict: bool = False,
    report_only: bool = False,
) -> tuple[MotionDataset | None, dict[str, Any]]:
    """Build or load a processed motion dataset."""
    manifest = load_motion_manifest(manifest_path)
    mapping = load_mapping(manifest["skeleton_mapping"]["resolved_path"])
    validate_required_mapping(mapping, REQUIRED_PHASE1_TARGETS)
    feature_layout = load_feature_layout(manifest["feature_config"]["resolved_path"])
    key = cache_key(manifest=manifest, mapping=mapping, feature_layout=feature_layout)
    cache_dir = cache_dir_for_key(key)
    dataset_id = manifest["dataset_id"]
    out_dir = Path(output_dir) if output_dir else PROJECT_ROOT / "artifacts" / "motion" / dataset_id
    out_dir.mkdir(parents=True, exist_ok=True)

    if not no_cache and not force_rebuild and is_cache_hit(cache_dir, key):
        cache_npz = cache_dir / "processed_dataset.npz"
        if not report_only:
            shutil.copy2(cache_npz, out_dir / "processed_dataset.npz")
        report = json.loads((cache_dir / "validation_report.json").read_text(encoding="utf-8"))
        return (load_processed_dataset(cache_npz), report) if not report_only else (None, report)

    target = load_target_model_info(manifest["target"]["resolved_xml_path"])
    feature_layout["selected_joint_indices"] = [
        target.actuator_joint_names.index(name)
        for name in feature_layout["selected_joint_names"]
    ]
    clips = []
    reports = []
    sampling = manifest.get("sampling", {})
    window_length = int(sampling.get("window_length", 2))
    frame_stride = int(sampling.get("frame_stride", 1))
    for clip_entry in manifest.get("clips", []):
        if not clip_entry.get("enabled", True):
            continue
        try:
            clip = retarget_clip(
                clip_entry["resolved_path"],
                manifest=manifest,
                mapping=mapping,
                target=target,
                feature_layout=feature_layout,
            )
            report = validate_processed_clip(
                clip,
                target=target,
                manifest=manifest,
                window_length=window_length,
                frame_stride=frame_stride,
            )
            reports.append(report)
            if report["status"] == "rejected":
                if strict:
                    raise ValueError(f"Rejected clip in strict mode: {report}")
                continue
            clips.append(clip)
        except Exception as exc:
            report = {
                "clip": clip_entry.get("path"),
                "status": "rejected",
                "errors": [str(exc)],
                "warnings": [],
                "frames_before": 0,
                "frames_after": 0,
                "duration": 0.0,
                "average_root_speed": 0.0,
                "mapped_dofs": 0,
                "valid_amp_windows": 0,
            }
            reports.append(report)
            if strict:
                raise

    if not clips and not report_only:
        raise ValueError("No clips accepted by motion dataset pipeline.")

    report = {
        "dataset_id": dataset_id,
        "manifest_sha256": manifest["manifest_sha256"],
        "cache_key": key,
        "mapping_summary": mapping_summary(mapping),
        "coordinate_system": mapping.get("coordinate_system", {}),
        "feature_layout": feature_layout,
        "clips": reports,
        "accepted_clip_count": sum(1 for row in reports if row["status"] != "rejected"),
        "rejected_clip_count": sum(1 for row in reports if row["status"] == "rejected"),
    }
    if report_only:
        write_reports(out_dir, report, None)
        return None, report

    features = pad_array([clip.features for clip in clips])
    qpos = pad_array([clip.qpos for clip in clips])
    qvel = pad_array([clip.qvel for clip in clips])
    root_position = pad_array([clip.root_position for clip in clips])
    root_orientation = pad_array([clip.root_orientation for clip in clips])
    root_linear_velocity_local = pad_array([clip.root_linear_velocity_local for clip in clips])
    root_angular_velocity_local = pad_array([clip.root_angular_velocity_local for clip in clips])
    joint_positions = pad_array([clip.joint_positions for clip in clips])
    joint_velocities = pad_array([clip.joint_velocities for clip in clips])
    valid_frame_mask = pad_array([clip.valid_frame_mask[:, None] for clip in clips], False)[:, :, 0].astype(bool)
    frame_counts = np.asarray([clip.frame_count for clip in clips], dtype=np.int32)
    clip_paths = [relative_to_project_or_absolute(clip.source_path) for clip in clips]
    sampling_distribution = build_sampling_distribution(
        frame_counts,
        clip_paths,
        sampling.get("distribution", "uniform_by_clip"),
    )
    metadata = {
        "dataset_id": dataset_id,
        "manifest": manifest,
        "cache_key": key,
        "target": {
            "xml_path": manifest["target"]["resolved_xml_path"],
            "xml_sha256": target.xml_sha256,
            "nq": target.nq,
            "nv": target.nv,
            "nu": target.nu,
        },
        "clip_paths": clip_paths,
        "frame_dt": float(1.0 / manifest["target"]["control_hz"]),
        "preprocessing_version": clips[0].metadata["preprocessing_version"],
        "sampling": sampling_distribution,
    }
    dataset = MotionDataset(
        dataset_id=dataset_id,
        clips=clips,
        features=features,
        qpos=qpos,
        qvel=qvel,
        root_position=root_position,
        root_orientation=root_orientation,
        root_linear_velocity_local=root_linear_velocity_local,
        root_angular_velocity_local=root_angular_velocity_local,
        joint_positions=joint_positions,
        joint_velocities=joint_velocities,
        valid_frame_mask=valid_frame_mask,
        frame_counts=frame_counts,
        feature_layout=feature_layout,
        metadata=metadata,
    )
    write_dataset(out_dir / "processed_dataset.npz", dataset)
    write_reports(out_dir, report, sampling_distribution)
    if not no_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        write_dataset(cache_dir / "processed_dataset.npz", dataset)
        write_reports(cache_dir, report, sampling_distribution)
        write_cache_metadata(cache_dir, {"cache_key": key, "dataset_id": dataset_id})
    return dataset, report


def write_dataset(path: Path, dataset: MotionDataset) -> None:
    """Save a processed dataset as versioned NPZ plus JSON metadata."""
    np.savez_compressed(
        path,
        features=dataset.features,
        qpos=dataset.qpos,
        qvel=dataset.qvel,
        root_position=dataset.root_position,
        root_orientation=dataset.root_orientation,
        root_linear_velocity_local=dataset.root_linear_velocity_local,
        root_angular_velocity_local=dataset.root_angular_velocity_local,
        joint_positions=dataset.joint_positions,
        joint_velocities=dataset.joint_velocities,
        valid_frame_mask=dataset.valid_frame_mask,
        frame_counts=dataset.frame_counts,
        metadata=json.dumps(dataset.metadata),
        feature_layout=json.dumps(dataset.feature_layout),
    )


def load_processed_dataset(path: str | Path) -> MotionDataset:
    """Load a processed dataset NPZ. Clip objects are not reconstructed."""
    data = np.load(resolve_path(path), allow_pickle=False)
    metadata = json.loads(str(data["metadata"]))
    feature_layout = json.loads(str(data["feature_layout"]))
    return MotionDataset(
        dataset_id=metadata["dataset_id"],
        clips=[],
        features=data["features"],
        qpos=data["qpos"],
        qvel=data["qvel"],
        root_position=data["root_position"],
        root_orientation=data["root_orientation"],
        root_linear_velocity_local=data["root_linear_velocity_local"],
        root_angular_velocity_local=data["root_angular_velocity_local"],
        joint_positions=data["joint_positions"],
        joint_velocities=data["joint_velocities"],
        valid_frame_mask=data["valid_frame_mask"],
        frame_counts=data["frame_counts"],
        feature_layout=feature_layout,
        metadata=metadata,
    )


def write_reports(
    out_dir: Path,
    report: dict[str, Any],
    sampling_distribution: dict[str, Any] | None,
) -> None:
    """Write JSON/Markdown reports and feature layout."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "validation_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    (out_dir / "feature_layout.json").write_text(
        json.dumps(report["feature_layout"], indent=2),
        encoding="utf-8",
    )
    layout_id = report["feature_layout"].get("feature_config_id")
    if layout_id:
        layout_artifact = PROJECT_ROOT / "artifacts" / "motion" / f"{layout_id}.json"
        layout_artifact.parent.mkdir(parents=True, exist_ok=True)
        layout_artifact.write_text(
            json.dumps(report["feature_layout"], indent=2),
            encoding="utf-8",
        )
    if sampling_distribution is not None:
        (out_dir / "sampling_distribution.json").write_text(
            json.dumps(sampling_distribution, indent=2),
            encoding="utf-8",
        )
    (out_dir / "dataset_metadata.json").write_text(
        json.dumps(
            {
                "dataset_id": report["dataset_id"],
                "manifest_sha256": report["manifest_sha256"],
                "cache_key": report["cache_key"],
                "accepted_clip_count": report["accepted_clip_count"],
                "rejected_clip_count": report["rejected_clip_count"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    lines = [
        f"# Motion Dataset Validation: {report['dataset_id']}",
        "",
        f"Manifest SHA-256: `{report['manifest_sha256']}`",
        f"Cache key: `{report['cache_key']}`",
        "",
        "| clip | status | frames before | frames after | duration | average root speed | mapped DoFs | warnings | valid AMP windows |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for row in report["clips"]:
        warnings_text = ", ".join(row.get("warnings", [])) or "none"
        lines.append(
            f"| {row['clip']} | {row['status']} | {row['frames_before']} | "
            f"{row['frames_after']} | {row['duration']:.3f} | "
            f"{row['average_root_speed']:.3f} | {row['mapped_dofs']} | "
            f"{warnings_text} | {row['valid_amp_windows']} |"
        )
    (out_dir / "validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
