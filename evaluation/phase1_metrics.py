"""Pure result summarization helpers for Phase 1 evaluation."""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from typing import Any


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate deterministic scenario rows without inventing missing data."""
    if not rows:
        return {"scenario_count": 0, "goal_success_rate": None}
    success = [float(bool(row.get("goal_success"))) for row in rows]
    by_category: dict[str, list[float]] = defaultdict(list)
    termination = Counter()
    for row, value in zip(rows, success):
        by_category[str(row["category"])].append(value)
        termination[str(row.get("termination_reason", "none"))] += 1
    numeric_fields = (
        "connected_goals",
        "time_to_goal_seconds",
        "path_length",
        "path_efficiency",
        "final_position_error",
        "final_yaw_error_rad",
        "foot_slip",
        "action_rate",
        "mechanical_power",
        "upright",
        "root_stability",
        "velocity_smoothness",
        "amp_style_reward",
    )
    summary: dict[str, Any] = {
        "scenario_count": len(rows),
        "goal_success_rate": statistics.fmean(success),
        "success_rate_by_category": {
            category: statistics.fmean(values)
            for category, values in sorted(by_category.items())
        },
        "fall_rate": statistics.fmean(
            float(str(row.get("termination_reason", "")).startswith("fall"))
            for row in rows
        ),
        "termination_reason_distribution": dict(termination),
    }
    for field in numeric_fields:
        values = [
            float(row[field])
            for row in rows
            if row.get(field) is not None
        ]
        summary[f"mean_{field}"] = statistics.fmean(values) if values else None
    return summary


def experimental_status(seed_count: int) -> str:
    if seed_count <= 0:
        return "PHASE1_EXPERIMENTS_NOT_RUN"
    if seed_count == 1:
        return "PHASE1_PRELIMINARY_SINGLE_SEED"
    if seed_count < 3:
        return "PHASE1_MULTI_SEED_PARTIAL"
    return "PHASE1_MULTI_SEED_PARTIAL"
