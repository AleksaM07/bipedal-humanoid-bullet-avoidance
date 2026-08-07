"""Inspect a processed Phase 1 motion dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from motion.dataset import load_processed_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default="artifacts/motion/cmu_walk_phase1_v1/processed_dataset.npz",
        help="Processed dataset NPZ.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = load_processed_dataset(args.dataset)
    metadata = dataset.metadata
    clip_paths = metadata.get("clip_paths", [])
    frame_counts = dataset.frame_counts
    valid_frames = int(np.sum(frame_counts))
    root_speed = np.linalg.norm(dataset.root_linear_velocity_local[:, :, :2], axis=-1)
    feature_dim = int(dataset.features.shape[-1])
    print(f"dataset_id: {dataset.dataset_id}")
    print(f"clips: {len(frame_counts)}")
    print(f"valid_frames: {valid_frames}")
    print(f"duration_s: {float(valid_frames * metadata.get('frame_dt', 0.02)):.3f}")
    print(f"feature_dim: {feature_dim}")
    print(f"mapped_joints: {dataset.feature_layout.get('selected_joint_names', [])}")
    print("unsupported_joints: see validation_report.json mapping_summary")
    print(
        "root_speed_mean_max: "
        f"{float(np.mean(root_speed)):.3f} / {float(np.max(root_speed)):.3f}"
    )
    print(f"preprocessing_version: {metadata.get('preprocessing_version')}")
    print(f"cache_key: {metadata.get('cache_key')}")
    print("sampling_distribution:")
    print(json.dumps(metadata.get("sampling", {}), indent=2))
    print("clips:")
    for index, path in enumerate(clip_paths):
        print(f"  {index}: {path} frames={int(frame_counts[index])}")


if __name__ == "__main__":
    main()
