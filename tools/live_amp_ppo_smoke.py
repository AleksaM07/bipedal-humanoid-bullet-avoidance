"""Run a tiny live AMP reward + Brax PPO technical smoke."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from amp.live_ppo import run_live_amp_ppo_smoke


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument(
        "--output-dir",
        default="artifacts/amp_live_smoke/phase1_amp_bootstrap_v16",
    )
    args = parser.parse_args()
    result = run_live_amp_ppo_smoke(args.output_dir, updates=args.updates)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
