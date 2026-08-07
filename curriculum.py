"""JAX-safe Phase 1 locomotion curriculum utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


STANDING = 0
SLOW_FORWARD = 1
NORMAL_FORWARD = 2
FAST_FORWARD = 3
MIXED_FORWARD = 4
TURNING_IN_PLACE = 5
HEADING_CONDITIONED = 6
STOP_FROM_MOTION = 7
NUM_LEVELS = 8


@dataclass(frozen=True)
class CurriculumConfig:
    """Experimentally selected curriculum thresholds and commands."""

    ema_alpha: float = 0.2
    promote_threshold: float = 0.85
    demote_threshold: float = 0.35
    min_episodes_before_promotion: int = 3
    min_episodes_before_demotion: int = 2
    command_hold_steps: int = 100
    early_command_hold_steps: int = 200
    slow_speed: tuple[float, float] = (0.3, 0.6)
    normal_speed: tuple[float, float] = (0.4, 0.8)
    fast_speed: tuple[float, float] = (0.6, 1.0)
    yaw_rate_range: tuple[float, float] = (-0.6, 0.6)
    experimental_speed_bands: tuple[tuple[float, float], ...] = (
        (0.8, 1.0),
        (1.0, 1.2),
        (1.2, 1.4),
        (1.4, 1.6),
        (1.6, 1.8),
        (1.8, 2.0),
    )
    survival_weight: float = 0.20
    linear_tracking_weight: float = 0.25
    yaw_tracking_weight: float = 0.15
    upright_weight: float = 0.15
    style_weight: float = 0.15
    stop_success_weight: float = 0.10


@dataclass
class CurriculumState:
    """Per-environment curriculum arrays."""

    level: jax.Array
    episode_success_count: jax.Array
    episode_failure_count: jax.Array
    success_ema: jax.Array
    episodes_at_level: jax.Array
    promotion_count: jax.Array
    demotion_count: jax.Array

    @property
    def rolling_success(self) -> jax.Array:
        """Backward-compatible alias used by earlier Phase 1 tests."""
        return self.success_ema


def init_curriculum_state(num_envs: int, start_level: int = 0) -> CurriculumState:
    """Create JAX-array curriculum state."""
    return CurriculumState(
        level=jnp.full((num_envs,), start_level, dtype=jnp.int32),
        episode_success_count=jnp.zeros((num_envs,), dtype=jnp.int32),
        episode_failure_count=jnp.zeros((num_envs,), dtype=jnp.int32),
        success_ema=jnp.zeros((num_envs,), dtype=jnp.float32),
        episodes_at_level=jnp.zeros((num_envs,), dtype=jnp.int32),
        promotion_count=jnp.zeros((num_envs,), dtype=jnp.int32),
        demotion_count=jnp.zeros((num_envs,), dtype=jnp.int32),
    )


def command_for_level(
    rng: jax.Array,
    level: jax.Array,
    config: CurriculumConfig = CurriculumConfig(),
) -> jax.Array:
    """Sample desired [forward, lateral, yaw_rate] command per env."""
    num_envs = level.shape[0]
    keys = jax.random.split(rng, 3)
    uniform = jax.random.uniform(keys[0], (num_envs,), dtype=jnp.float32)
    yaw_uniform = jax.random.uniform(keys[1], (num_envs,), dtype=jnp.float32)
    slow = config.slow_speed[0] + uniform * (config.slow_speed[1] - config.slow_speed[0])
    normal = config.normal_speed[0] + uniform * (config.normal_speed[1] - config.normal_speed[0])
    fast = config.fast_speed[0] + uniform * (config.fast_speed[1] - config.fast_speed[0])
    mixed = jnp.where(uniform < 0.33, slow, jnp.where(uniform < 0.66, normal, fast))
    forward = jnp.select(
        [
            level == STANDING,
            level == SLOW_FORWARD,
            level == NORMAL_FORWARD,
            level == FAST_FORWARD,
            level == MIXED_FORWARD,
            level == STOP_FROM_MOTION,
        ],
        [jnp.zeros_like(slow), slow, normal, fast, mixed, jnp.zeros_like(slow)],
        default=normal,
    )
    yaw = jnp.where(
        (level == TURNING_IN_PLACE) | (level == HEADING_CONDITIONED),
        config.yaw_rate_range[0]
        + yaw_uniform * (config.yaw_rate_range[1] - config.yaw_rate_range[0]),
        0.0,
    )
    lateral = jnp.zeros_like(forward)
    return jnp.stack([forward, lateral, yaw], axis=-1)


def update_curriculum_state(
    state: CurriculumState,
    success: jax.Array,
    failure: jax.Array,
    config: CurriculumConfig = CurriculumConfig(),
) -> CurriculumState:
    """Update curriculum levels with EMA promotion/demotion."""
    success_f = success.astype(jnp.float32)
    rolling = (1.0 - config.ema_alpha) * state.success_ema + config.ema_alpha * success_f
    episodes = state.episodes_at_level + 1
    can_promote = (
        (rolling >= config.promote_threshold)
        & (episodes >= config.min_episodes_before_promotion)
        & (state.level < STOP_FROM_MOTION)
    )
    can_demote = (
        (rolling <= config.demote_threshold)
        & failure
        & (episodes >= config.min_episodes_before_demotion)
        & (state.level > STANDING)
    )
    level = jnp.where(can_promote, state.level + 1, state.level)
    level = jnp.where(can_demote, level - 1, level)
    changed = can_promote | can_demote
    return CurriculumState(
        level=level,
        episode_success_count=state.episode_success_count + success.astype(jnp.int32),
        episode_failure_count=state.episode_failure_count + failure.astype(jnp.int32),
        success_ema=jnp.where(changed, 0.0, rolling),
        episodes_at_level=jnp.where(changed, 0, episodes),
        promotion_count=state.promotion_count + can_promote.astype(jnp.int32),
        demotion_count=state.demotion_count + can_demote.astype(jnp.int32),
    )


def standing_success(
    horizontal_speed: jax.Array,
    yaw_rate: jax.Array,
    upright: jax.Array,
    root_height: jax.Array,
    style_reward: jax.Array,
) -> jax.Array:
    """Return standing success mask."""
    return (
        (horizontal_speed < 0.12)
        & (jnp.abs(yaw_rate) < 0.15)
        & (upright > 0.8)
        & (root_height > 0.8)
        & (style_reward > 0.0)
    )


def command_hold_steps_for_level(
    level: jax.Array,
    config: CurriculumConfig = CurriculumConfig(),
) -> jax.Array:
    """Use longer command holds for early standing/forward levels."""
    return jnp.where(
        level <= NORMAL_FORWARD,
        config.early_command_hold_steps,
        config.command_hold_steps,
    ).astype(jnp.int32)


def curriculum_performance_score(
    *,
    survived: jax.Array,
    linear_tracking: jax.Array,
    yaw_tracking: jax.Array,
    upright: jax.Array,
    style_quality: jax.Array,
    stop_success: jax.Array,
    config: CurriculumConfig = CurriculumConfig(),
) -> jax.Array:
    """Combine dimensionless quality signals without mixing m/s and rad/s."""
    return (
        config.survival_weight * survived
        + config.linear_tracking_weight * linear_tracking
        + config.yaw_tracking_weight * yaw_tracking
        + config.upright_weight * upright
        + config.style_weight * style_quality
        + config.stop_success_weight * stop_success
    )


def save_curriculum_checkpoint(path: str | Path, state: CurriculumState) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        target,
        level=np.asarray(state.level),
        episode_success_count=np.asarray(state.episode_success_count),
        episode_failure_count=np.asarray(state.episode_failure_count),
        success_ema=np.asarray(state.success_ema),
        episodes_at_level=np.asarray(state.episodes_at_level),
        promotion_count=np.asarray(state.promotion_count),
        demotion_count=np.asarray(state.demotion_count),
    )


def load_curriculum_checkpoint(path: str | Path) -> CurriculumState:
    data = np.load(path)
    success_ema = data["success_ema"] if "success_ema" in data else data["rolling_success"]
    return CurriculumState(
        level=jnp.asarray(data["level"]),
        episode_success_count=jnp.asarray(data["episode_success_count"]),
        episode_failure_count=jnp.asarray(data["episode_failure_count"]),
        success_ema=jnp.asarray(success_ema),
        episodes_at_level=jnp.asarray(data["episodes_at_level"]),
        promotion_count=jnp.asarray(data["promotion_count"]),
        demotion_count=jnp.asarray(data["demotion_count"]),
    )
