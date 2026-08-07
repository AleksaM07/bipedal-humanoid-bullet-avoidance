"""Shared data containers for the Phase 1 motion pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


PIPELINE_SCHEMA_VERSION = 1
PREPROCESSING_VERSION = "phase1_motion_pipeline_v1"


@dataclass(frozen=True)
class ParsedBvhClip:
    """Parsed BVH motion and channel metadata."""

    path: Path
    channels: tuple[tuple[str, str], ...]
    motion: np.ndarray
    frames: int
    frame_time: float
    joint_offsets: dict[str, np.ndarray]
    joint_parents: dict[str, str | None]


@dataclass(frozen=True)
class TargetModelInfo:
    """Target MuJoCo actuator/joint metadata used by retargeting."""

    xml_path: Path
    xml_sha256: str
    actuator_joint_names: tuple[str, ...]
    default_ctrl: np.ndarray
    lower_limits: np.ndarray
    upper_limits: np.ndarray
    nq: int
    nv: int
    nu: int


@dataclass
class ProcessedMotionClip:
    """Stable processed format consumed by future AMP code."""

    clip_id: str
    source_path: Path
    frame_dt: float
    frame_count: int
    qpos: np.ndarray
    qvel: np.ndarray
    root_position: np.ndarray
    root_orientation: np.ndarray
    root_height: np.ndarray
    root_linear_velocity_local: np.ndarray
    root_angular_velocity_local: np.ndarray
    joint_positions: np.ndarray
    joint_velocities: np.ndarray
    selected_joint_names: tuple[str, ...]
    contact_features: np.ndarray
    valid_frame_mask: np.ndarray
    features: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MotionDataset:
    """Padded, static-shape motion dataset."""

    dataset_id: str
    clips: list[ProcessedMotionClip]
    features: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    root_position: np.ndarray
    root_orientation: np.ndarray
    root_linear_velocity_local: np.ndarray
    root_angular_velocity_local: np.ndarray
    joint_positions: np.ndarray
    joint_velocities: np.ndarray
    valid_frame_mask: np.ndarray
    frame_counts: np.ndarray
    feature_layout: dict[str, Any]
    metadata: dict[str, Any]
