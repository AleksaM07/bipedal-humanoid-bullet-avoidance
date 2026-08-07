"""Stable integer termination taxonomy for Phase 1 infrastructure."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TerminationReason:
    """Integer reason codes kept out of JIT string handling."""

    NONE: int = 0
    FALL_LOW_ROOT: int = 1
    FALL_TORSO_TIP: int = 2
    ILLEGAL_GROUND_CONTACT: int = 3
    OUT_OF_BOUNDS: int = 4
    NUMERICAL_FAILURE: int = 5
    TIMEOUT: int = 6


TERMINATION_REASON = TerminationReason()

TERMINATION_REASON_NAMES: dict[int, str] = {
    TERMINATION_REASON.NONE: "none",
    TERMINATION_REASON.FALL_LOW_ROOT: "fall_low_root",
    TERMINATION_REASON.FALL_TORSO_TIP: "fall_torso_tip",
    TERMINATION_REASON.ILLEGAL_GROUND_CONTACT: "illegal_ground_contact",
    TERMINATION_REASON.OUT_OF_BOUNDS: "out_of_bounds",
    TERMINATION_REASON.NUMERICAL_FAILURE: "numerical_failure",
    TERMINATION_REASON.TIMEOUT: "timeout",
}

TERMINATION_METRIC_NAMES: tuple[str, ...] = tuple(
    f"termination/{name}" for name in TERMINATION_REASON_NAMES.values()
)


def termination_reason_name(reason: int) -> str:
    """Return a stable human-readable reason name for logging/evaluation."""
    return TERMINATION_REASON_NAMES.get(int(reason), f"unknown_{int(reason)}")
