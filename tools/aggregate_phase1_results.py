"""Aggregate comparable Phase 1 evaluation results across seeds."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def descriptive(values: list[float]) -> dict[str, float | None]:
    return {
        "mean": statistics.fmean(values) if values else None,
        "std": statistics.stdev(values) if len(values) > 1 else 0.0 if values else None,
        "median": statistics.median(values) if values else None,
        "count": len(values),
    }


def aggregate_payloads(payloads: list[dict[str, Any]]) -> dict[str, Any]:
    budgets = sorted({str(payload.get("budget_class", "unspecified")) for payload in payloads})
    warnings = []
    if len(budgets) > 1:
        warnings.append(
            "NON_COMPARABLE_BUDGETS: results are grouped by budget and must not be used as one comparison."
        )
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for payload in payloads:
        key = f"{payload.get('experiment_id', 'unknown')}::{payload.get('budget_class', 'unspecified')}"
        groups[key].append(payload)
    aggregated = {}
    for key, group in groups.items():
        scenario_rows = [row for payload in group for row in payload.get("scenarios", [])]
        speed_rows = [row for payload in group for row in payload.get("speed_sweep", [])]
        per_category: dict[str, list[float]] = defaultdict(list)
        per_speed: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for row in scenario_rows:
            per_category[str(row.get("category"))].append(float(bool(row.get("goal_success"))))
        for row in speed_rows:
            speed = str(row.get("commanded_speed"))
            for metric in ("goal_success", "fall", "foot_slip", "amp_style_reward", "speed_tracking_error"):
                if row.get(metric) is not None:
                    per_speed[speed][metric].append(float(row[metric]))
        seed_values = sorted({int(payload["seed"]) for payload in group if "seed" in payload})
        aggregated[key] = {
            "seed_count": len(seed_values),
            "seeds": seed_values,
            "goal_success": descriptive(
                [float(bool(row.get("goal_success"))) for row in scenario_rows]
            ),
            "connected_goals": descriptive(
                [float(row["connected_goals"]) for row in scenario_rows if row.get("connected_goals") is not None]
            ),
            "wall_clock_seconds": descriptive(
                [float(payload["wall_clock_seconds"]) for payload in group if payload.get("wall_clock_seconds") is not None]
            ),
            "transitions": descriptive(
                [float(payload["transitions"]) for payload in group if payload.get("transitions") is not None]
            ),
            "success_by_category": {
                category: descriptive(values) for category, values in sorted(per_category.items())
            },
            "per_speed": {
                speed: {metric: descriptive(values) for metric, values in metrics.items()}
                for speed, metrics in sorted(per_speed.items(), key=lambda item: float(item[0]))
            },
        }
    return {
        "schema_version": 1,
        "input_count": len(payloads),
        "budget_classes": budgets,
        "warnings": warnings,
        "groups": aggregated,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase1_results/aggregate.json"))
    args = parser.parse_args()
    paths: list[Path] = []
    for value in args.inputs:
        if value.is_dir():
            paths.extend(value.rglob("phase1_evaluation.json"))
        else:
            paths.append(value)
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    result = aggregate_payloads(payloads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    markdown = ["# Phase 1 Aggregate", "", f"Inputs: `{len(payloads)}`", ""]
    markdown.extend(f"- {warning}" for warning in result["warnings"])
    args.output.with_suffix(".md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
