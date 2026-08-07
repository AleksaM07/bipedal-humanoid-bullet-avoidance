"""JAX-safe Phase 1 goal-conditioned locomotion utilities."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp


APPROACH = 0
BRAKE = 1
ORIENT = 2
DWELL = 3
RESAMPLE = 4


@dataclass(frozen=True)
class GoalConfig:
    """Experimentally selected goal thresholds."""

    target_radius: float = 0.35
    brake_radius: float = 0.7
    speed_tolerance: float = 0.15
    yaw_tolerance_rad: float = 0.2617993878
    dwell_steps: int = 75
    min_distance: float = 0.5
    max_distance: float = 2.5
    short_distance: tuple[float, float] = (0.5, 1.0)
    long_distance: tuple[float, float] = (1.0, 2.5)
    approach_speed_range: tuple[float, float] = (0.3, 0.6)
    max_yaw_rate: float = 0.6


@dataclass
class GoalState:
    """Goal state arrays."""

    target_xy: jax.Array
    final_yaw: jax.Array
    phase: jax.Array
    dwell_counter: jax.Array
    previous_distance: jax.Array
    connected_goals_count: jax.Array


def sample_targets(
    rng: jax.Array,
    root_xy: jax.Array,
    root_yaw: jax.Array,
    level: jax.Array,
    config: GoalConfig = GoalConfig(),
) -> tuple[jax.Array, jax.Array]:
    """Sample target positions in front/lateral/behind curriculum levels."""
    num_envs = root_xy.shape[0]
    k1, k2, k3 = jax.random.split(rng, 3)
    distance_uniform = jax.random.uniform(k1, (num_envs,))
    short_distance = config.short_distance[0] + distance_uniform * (
        config.short_distance[1] - config.short_distance[0]
    )
    long_distance = config.long_distance[0] + distance_uniform * (
        config.long_distance[1] - config.long_distance[0]
    )
    full_distance = config.min_distance + distance_uniform * (
        config.max_distance - config.min_distance
    )
    if abs(config.max_distance - config.min_distance) < 1e-9:
        distance = full_distance
    else:
        distance = jnp.where(
            level == 0,
            short_distance,
            jnp.where(level == 1, long_distance, full_distance),
        )
    base_angle = jnp.select(
        [level == 0, level == 1, level == 2, level == 4],
        [
            jnp.zeros((num_envs,)),
            jnp.zeros((num_envs,)),
            jax.random.uniform(k2, (num_envs,), minval=-1.57079632679, maxval=1.57079632679),
            jax.random.uniform(k2, (num_envs,), minval=2.35, maxval=3.93),
        ],
        default=jax.random.uniform(k2, (num_envs,), minval=-jnp.pi, maxval=jnp.pi),
    )
    world_angle = root_yaw + base_angle
    offset = jnp.stack([jnp.cos(world_angle), jnp.sin(world_angle)], axis=-1) * distance[:, None]
    final_yaw = jnp.where(
        level >= 5,
        jax.random.uniform(k3, (num_envs,), minval=-jnp.pi, maxval=jnp.pi),
        root_yaw,
    )
    return root_xy + offset, final_yaw


def init_goal_state(
    rng: jax.Array,
    root_xy: jax.Array,
    root_yaw: jax.Array,
    level: jax.Array,
    config: GoalConfig = GoalConfig(),
) -> GoalState:
    """Initialize goal state."""
    target_xy, final_yaw = sample_targets(rng, root_xy, root_yaw, level, config)
    distance = jnp.linalg.norm(target_xy - root_xy, axis=-1)
    return GoalState(
        target_xy=target_xy,
        final_yaw=final_yaw,
        phase=jnp.full((root_xy.shape[0],), APPROACH, dtype=jnp.int32),
        dwell_counter=jnp.zeros((root_xy.shape[0],), dtype=jnp.int32),
        previous_distance=distance,
        connected_goals_count=jnp.zeros((root_xy.shape[0],), dtype=jnp.int32),
    )


def rotate_to_heading_frame(vector_xy: jax.Array, yaw: jax.Array) -> jax.Array:
    """Rotate world XY vector into local heading frame."""
    c = jnp.cos(-yaw)
    s = jnp.sin(-yaw)
    x = c * vector_xy[..., 0] - s * vector_xy[..., 1]
    y = s * vector_xy[..., 0] + c * vector_xy[..., 1]
    return jnp.stack([x, y], axis=-1)


def goal_observation(
    state: GoalState,
    root_xy: jax.Array,
    root_yaw: jax.Array,
    include_phase: bool = True,
) -> jax.Array:
    """Return local-heading target observation."""
    relative = state.target_xy - root_xy
    local = rotate_to_heading_frame(relative, root_yaw)
    distance = jnp.linalg.norm(relative, axis=-1, keepdims=True)
    yaw_error = state.final_yaw - root_yaw
    obs = [local, distance, jnp.sin(yaw_error)[:, None], jnp.cos(yaw_error)[:, None]]
    if include_phase:
        obs.append(state.phase[:, None].astype(jnp.float32))
    return jnp.concatenate(obs, axis=-1)


def update_goal_state(
    rng: jax.Array,
    state: GoalState,
    root_xy: jax.Array,
    root_yaw: jax.Array,
    speed: jax.Array,
    level: jax.Array,
    config: GoalConfig = GoalConfig(),
    upright: jax.Array | None = None,
) -> tuple[GoalState, dict[str, jax.Array]]:
    """Advance goal state machine without resetting physics."""
    distance = jnp.linalg.norm(state.target_xy - root_xy, axis=-1)
    yaw_error = jnp.abs(jnp.arctan2(jnp.sin(state.final_yaw - root_yaw), jnp.cos(state.final_yaw - root_yaw)))
    near = distance <= config.target_radius
    brake = distance <= config.brake_radius
    stopped = speed <= config.speed_tolerance
    yaw_ok = yaw_error <= config.yaw_tolerance_rad
    phase = state.phase
    phase = jnp.where((phase == APPROACH) & brake, BRAKE, phase)
    phase = jnp.where((phase == BRAKE) & near & stopped, ORIENT, phase)
    phase = jnp.where((phase == ORIENT) & yaw_ok, DWELL, phase)
    stable = jnp.ones_like(stopped) if upright is None else upright >= 0.8
    dwell_valid = (phase == DWELL) & near & stopped & yaw_ok & stable
    dwell_counter = jnp.where(dwell_valid, state.dwell_counter + 1, 0)
    success = dwell_counter >= config.dwell_steps
    target_xy, final_yaw = sample_targets(rng, root_xy, root_yaw, level, config)
    target_xy = jnp.where(success[:, None], target_xy, state.target_xy)
    final_yaw = jnp.where(success, final_yaw, state.final_yaw)
    phase = jnp.where(success, APPROACH, phase)
    new_distance = jnp.linalg.norm(target_xy - root_xy, axis=-1)
    previous_distance = jnp.where(success, new_distance, distance)
    connected = state.connected_goals_count + success.astype(jnp.int32)
    new_state = GoalState(
        target_xy=target_xy,
        final_yaw=final_yaw,
        phase=phase,
        dwell_counter=jnp.where(success, 0, dwell_counter),
        previous_distance=previous_distance,
        connected_goals_count=connected,
    )
    metrics = {
        "goal/distance": distance,
        "goal/yaw_error": yaw_error,
        "goal/success": success.astype(jnp.float32),
        "goal/connected_goals_count": connected.astype(jnp.float32),
        "goal/dwell_counter": dwell_counter.astype(jnp.float32),
        "goal/dwell_valid": dwell_valid.astype(jnp.float32),
    }
    return new_state, metrics


def goal_reward(
    state: GoalState,
    new_state: GoalState,
    root_xy: jax.Array,
    root_yaw: jax.Array,
    speed: jax.Array,
    style_reward: jax.Array,
    config: GoalConfig = GoalConfig(),
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute grouped goal reward with progress reset protection."""
    distance = jnp.linalg.norm(state.target_xy - root_xy, axis=-1)
    progress = jnp.maximum(state.previous_distance - distance, -0.2)
    resampled = new_state.connected_goals_count > state.connected_goals_count
    progress = jnp.where(resampled, 0.0, progress)
    yaw_error = jnp.abs(jnp.arctan2(jnp.sin(state.final_yaw - root_yaw), jnp.cos(state.final_yaw - root_yaw)))
    relative_local = rotate_to_heading_frame(state.target_xy - root_xy, root_yaw)
    approach_yaw_error = jnp.arctan2(relative_local[..., 1], relative_local[..., 0])
    approach_orientation = jnp.where(
        distance > config.target_radius,
        jnp.exp(-2.0 * jnp.square(approach_yaw_error)),
        0.0,
    )
    braking = jnp.where(distance < config.brake_radius, jnp.exp(-10.0 * jnp.square(speed)), 0.0)
    final_orientation = jnp.exp(-4.0 * jnp.square(yaw_error))
    dwell = (new_state.phase == DWELL).astype(jnp.float32)
    success_bonus = (new_state.connected_goals_count > state.connected_goals_count).astype(jnp.float32)
    weighted_progress = 2.0 * progress
    weighted_braking = 0.2 * braking
    weighted_approach = 0.2 * approach_orientation
    weighted_final_orientation = 0.2 * final_orientation
    weighted_dwell = 0.1 * dwell
    weighted_success = success_bonus
    total = (
        weighted_progress
        + weighted_braking
        + weighted_approach
        + weighted_final_orientation
        + weighted_dwell
        + weighted_success
        + style_reward
    )
    return total, {
        "reward/goal_progress": weighted_progress,
        "reward/braking": weighted_braking,
        "reward/approach_orientation": weighted_approach,
        "reward/final_orientation": weighted_final_orientation,
        "reward/dwell": weighted_dwell,
        "reward/success_bonus": weighted_success,
        "reward/style": style_reward,
        "reward/final": total,
    }


def goal_command(
    state: GoalState,
    root_xy: jax.Array,
    root_yaw: jax.Array,
    config: GoalConfig = GoalConfig(),
) -> jax.Array:
    """Convert the active goal into the shared joystick command interface."""
    relative_local = rotate_to_heading_frame(state.target_xy - root_xy, root_yaw)
    distance = jnp.linalg.norm(relative_local, axis=-1)
    approach_error = jnp.arctan2(relative_local[..., 1], relative_local[..., 0])
    final_error = jnp.arctan2(
        jnp.sin(state.final_yaw - root_yaw),
        jnp.cos(state.final_yaw - root_yaw),
    )
    desired_speed = jnp.clip(
        distance,
        config.approach_speed_range[0],
        config.approach_speed_range[1],
    )
    desired_speed = desired_speed * jnp.clip(jnp.cos(approach_error), 0.0, 1.0)
    brake_scale = jnp.clip(distance / config.brake_radius, 0.0, 1.0)
    desired_speed = jnp.where(state.phase == BRAKE, desired_speed * brake_scale, desired_speed)
    desired_speed = jnp.where(state.phase >= ORIENT, 0.0, desired_speed)
    yaw_rate = jnp.clip(approach_error, -config.max_yaw_rate, config.max_yaw_rate)
    yaw_rate = jnp.where(
        state.phase >= ORIENT,
        jnp.clip(final_error, -config.max_yaw_rate, config.max_yaw_rate),
        yaw_rate,
    )
    yaw_rate = jnp.where(state.phase == DWELL, 0.0, yaw_rate)
    return jnp.stack([desired_speed, jnp.zeros_like(desired_speed), yaw_rate], axis=-1)


def joystick_goal_adapter(
    joystick_xy: jax.Array,
    root_xy: jax.Array,
    root_yaw: jax.Array,
    max_distance: float = 2.0,
) -> tuple[jax.Array, jax.Array]:
    """Map joystick direction/magnitude to a virtual goal target."""
    magnitude = jnp.linalg.norm(joystick_xy, axis=-1)
    direction_local = joystick_xy / jnp.maximum(magnitude[:, None], 1e-6)
    distance = jnp.where(magnitude > 1e-4, magnitude * max_distance, 0.0)
    c = jnp.cos(root_yaw)
    s = jnp.sin(root_yaw)
    direction_world = jnp.stack(
        [
            c * direction_local[:, 0] - s * direction_local[:, 1],
            s * direction_local[:, 0] + c * direction_local[:, 1],
        ],
        axis=-1,
    )
    target = root_xy + direction_world * distance[:, None]
    target = jnp.where(magnitude[:, None] > 1e-4, target, root_xy)
    return target, root_yaw


def write_goal_scenario_manifest(path: str | Path) -> None:
    """Write deterministic evaluation scenarios."""
    definitions = [
        ("short_front", [1.0, 0.0], 0.0),
        ("long_front", [2.0, 0.0], 0.0),
        ("lateral", [0.0, 1.5], 0.0),
        ("behind", [-1.75, 0.0], 0.0),
        ("large_turn", [-1.5, 1.5], 1.57079632679),
        ("stop_and_orient", [1.0, 0.0], 1.57079632679),
        ("connected_targets", [1.0, 0.5], 1.57079632679),
    ]
    scenarios = [
        {
            "scenario_id": f"{category}_seed{index}",
            "seed": index,
            "initial_position": [0.0, 0.0],
            "initial_yaw": 0.0,
            "target_position": target,
            "target_final_yaw": final_yaw,
            "time_limit": 500,
            "category": category,
        }
        for index, (category, target, final_yaw) in enumerate(definitions)
    ]
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"schema_version": 1, "scenarios": scenarios}, indent=2), encoding="utf-8")
