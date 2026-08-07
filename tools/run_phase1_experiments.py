"""Opt-in Phase 1 experiment command generator and runner."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path) -> dict:
    resolved = path if path.is_absolute() else PROJECT_ROOT / path
    return json.loads(resolved.read_text(encoding="utf-8"))


def build_train_command(
    config: dict,
    *,
    seed: int,
    stage: str | None,
    resume_from: Path | None,
) -> list[str]:
    selected = config
    if stage is not None:
        stages = config.get("stages", {})
        if stage not in stages:
            raise ValueError(f"Unknown stage {stage!r}; choices={sorted(stages)}")
        selected = stages[stage]
    command = [
        sys.executable,
        "train.py",
        "--preset",
        selected["preset"],
        "--seed",
        str(seed),
        "--timesteps",
        str(selected["timesteps"]),
        "--device",
        "gpu",
    ]
    physics_backend = selected.get(
        "physics_backend",
        config.get("physics_backend", "mjx_jax"),
    )
    command.extend(["--physics-backend", physics_backend])
    for key, flag in (("num_envs", "--num-envs"), ("batch_size", "--batch-size")):
        if key in selected:
            command.extend([flag, str(selected[key])])
    command.extend(str(value) for value in selected.get("extra_args", []))
    if resume_from is not None:
        command.extend(["--resume-from", str(resume_from)])
    return command


def build_evaluation_command(
    config: dict,
    *,
    seed: int,
    checkpoint: Path,
) -> list[str]:
    return [
        sys.executable,
        "tools/evaluate_phase1.py",
        "--checkpoint",
        str(checkpoint),
        "--scenario-manifest",
        config.get("scenario_manifest", "evaluation/scenarios/phase1_goal_v1.json"),
        "--seed",
        str(seed),
        "--metrics-output",
        f"artifacts/phase1_results/eval_seed_{seed}",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--stage")
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if args.execute and args.dry_run:
        parser.error("Choose either --execute or --dry-run.")
    config = load_config(args.config)
    seeds = [args.seed] if args.seed is not None else config.get("seeds", [7, 17, 27])
    commands = []
    for seed in seeds:
        if args.evaluate_only:
            if args.checkpoint is None:
                parser.error("--evaluate-only requires --checkpoint.")
            command = build_evaluation_command(config, seed=seed, checkpoint=args.checkpoint)
        else:
            command = build_train_command(
                config,
                seed=seed,
                stage=args.stage,
                resume_from=args.resume_from,
            )
        commands.append(command)
        print(subprocess.list2cmdline(command))
    if not args.execute:
        print("dry_run=true; pass --execute to launch the commands above")
        return
    for command in commands:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    main()
