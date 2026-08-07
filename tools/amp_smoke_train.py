"""Run a tiny technical AMP smoke update and checkpoint roundtrip."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from amp.trainer import run_amp_smoke
from amp.types import AMPConfig
from phase1_presets import V16_XML, get_preset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", default="phase1_amp_bootstrap_v16")
    parser.add_argument(
        "--dataset",
        default="artifacts/motion/cmu_walk_amp_initial_v1/processed_dataset.npz",
    )
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--expert-batch-size", type=int, default=32)
    parser.add_argument("--policy-batch-size", type=int, default=32)
    parser.add_argument("--output-dir", default="artifacts/amp_smoke/phase1_amp_bootstrap_v16")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    preset = get_preset(args.preset)
    if preset.get("env", {}).get("xml_path") != V16_XML:
        raise ValueError("AMP bootstrap preset must use canonical v16 XML.")
    config = AMPConfig(
        dataset_path=args.dataset,
        updates=args.updates,
        expert_batch_size=args.expert_batch_size,
        policy_batch_size=args.policy_batch_size,
    )
    result = run_amp_smoke(config, args.output_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "amp_smoke_result.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
