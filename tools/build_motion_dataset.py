"""Build or audit the Phase 1 processed motion dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from motion.dataset import build_motion_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        default="configs/motion/cmu_walk_phase1_v1.yaml",
        help="Motion dataset manifest YAML.",
    )
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset, report = build_motion_dataset(
        args.manifest,
        output_dir=args.output_dir,
        force_rebuild=args.force_rebuild,
        no_cache=args.no_cache,
        strict=args.strict,
        report_only=args.report_only,
    )
    accepted = report["accepted_clip_count"]
    rejected = report["rejected_clip_count"]
    print(f"dataset={report['dataset_id']} accepted={accepted} rejected={rejected}")
    print(f"cache_key={report['cache_key']}")
    if dataset is not None:
        print(f"features_shape={dataset.features.shape}")
        print(f"frame_counts={dataset.frame_counts.tolist()}")


if __name__ == "__main__":
    main()
