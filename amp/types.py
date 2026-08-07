"""AMP dataclasses and constants."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import optax
from flax import struct


AMP_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class AMPConfig:
    """Small technical AMP configuration for Phase 1 bootstrap."""

    dataset_path: str = "artifacts/motion/cmu_walk_amp_initial_v1/processed_dataset.npz"
    feature_config_path: str = "configs/motion/amp_features_phase1_v2.yaml"
    hidden_layer_sizes: tuple[int, ...] = (256, 128)
    activation: str = "tanh"
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    gradient_penalty_weight: float = 10.0
    expert_batch_size: int = 32
    policy_batch_size: int = 32
    window_length: int = 2
    frame_stride: int = 1
    updates: int = 3
    replay_capacity: int = 4096
    style_reward_weight: float = 0.2
    reward_epsilon: float = 1e-4
    reward_clip_max: float = 10.0


@struct.dataclass
class AMPTrainState:
    """Checkpointable AMP training state."""

    params: Any
    optimizer_state: optax.OptState
    normalizer: Any
    replay_buffer: Any
    step: int
