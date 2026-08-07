"""Minimal technical AMP trainer used by smoke tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import optax

from amp.checkpoint import load_amp_checkpoint, save_amp_checkpoint
from amp.discriminator import AMPDiscriminatorConfig, init_discriminator
from amp.loss import discriminator_loss, flatten_windows, style_reward
from amp.normalizer import init_normalizer, normalize, update_normalizer
from amp.replay_buffer import create_replay_buffer, insert_batch, sample_batch
from amp.types import AMPConfig, AMPTrainState
from motion.dataset import load_processed_dataset
from motion.sampler import sample_motion_windows


def make_policy_like_windows(expert_windows: jax.Array) -> jax.Array:
    """Create deterministic policy-like negatives for technical smoke tests."""
    flipped = jnp.flip(expert_windows, axis=1)
    return flipped.at[..., -1].multiply(0.5)


def create_amp_state(rng: jax.Array, config: AMPConfig, input_dim: int) -> tuple[Any, Any, AMPTrainState]:
    """Initialize model, optimizer, and AMP state."""
    model, params = init_discriminator(
        rng,
        input_dim,
        AMPDiscriminatorConfig(
            hidden_layer_sizes=config.hidden_layer_sizes,
            activation=config.activation,
        ),
    )
    optimizer = optax.adamw(config.learning_rate, weight_decay=config.weight_decay)
    optimizer_state = optimizer.init(params)
    feature_dim = input_dim // config.window_length
    state = AMPTrainState(
        params=params,
        optimizer_state=optimizer_state,
        normalizer=init_normalizer(feature_dim),
        replay_buffer=create_replay_buffer(
            config.replay_capacity,
            config.window_length,
            feature_dim,
        ),
        step=0,
    )
    return model, optimizer, state


def amp_update(
    rng: jax.Array,
    model: Any,
    optimizer: Any,
    state: AMPTrainState,
    expert_windows: jax.Array,
    policy_windows: jax.Array,
    config: AMPConfig,
) -> tuple[AMPTrainState, dict[str, float]]:
    """Run one discriminator update."""
    new_state, metrics = amp_update_jax(
        rng,
        model,
        optimizer,
        state,
        expert_windows,
        policy_windows,
        config,
    )
    return new_state, {key: float(value) for key, value in metrics.items()}


def amp_update_jax(
    rng: jax.Array,
    model: Any,
    optimizer: Any,
    state: AMPTrainState,
    expert_windows: jax.Array,
    policy_windows: jax.Array,
    config: AMPConfig,
) -> tuple[AMPTrainState, dict[str, jax.Array]]:
    """Run one JIT-compatible discriminator update."""
    normalizer, replay, expert_norm = amp_replay_insert_jax(
        state,
        expert_windows,
        policy_windows,
    )
    sampled_policy = amp_policy_sample_jax(
        replay,
        rng,
        config.policy_batch_size,
    )
    return amp_discriminator_update_jax(
        model,
        optimizer,
        state,
        normalizer,
        replay,
        expert_norm,
        sampled_policy,
        config,
    )


def amp_replay_insert_jax(
    state: AMPTrainState,
    expert_windows: jax.Array,
    policy_windows: jax.Array,
) -> tuple[Any, Any, jax.Array]:
    """Normalize current batches and insert policy windows into replay."""
    normalizer = update_normalizer(
        update_normalizer(state.normalizer, expert_windows),
        policy_windows,
    )
    expert_norm = normalize(normalizer, expert_windows)
    policy_norm = normalize(normalizer, policy_windows)
    replay = insert_batch(state.replay_buffer, policy_norm)
    return normalizer, replay, expert_norm


def amp_policy_sample_jax(
    replay: Any,
    rng: jax.Array,
    batch_size: int,
) -> jax.Array:
    """Sample a fixed-shape AMP policy batch from replay."""
    return sample_batch(replay, rng, batch_size)


def amp_discriminator_update_jax(
    model: Any,
    optimizer: Any,
    state: AMPTrainState,
    normalizer: Any,
    replay: Any,
    expert_norm: jax.Array,
    sampled_policy: jax.Array,
    config: AMPConfig,
) -> tuple[AMPTrainState, dict[str, jax.Array]]:
    """Update discriminator parameters from prepared fixed-shape batches."""

    def loss_fn(params):
        return discriminator_loss(
            model.apply,
            params,
            expert_norm,
            sampled_policy,
            gradient_penalty_weight=config.gradient_penalty_weight,
            weight_decay=0.0,
        )

    (loss_value, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
    updates, optimizer_state = optimizer.update(grads, state.optimizer_state, state.params)
    params = optax.apply_updates(state.params, updates)
    logits = model.apply(params, flatten_windows(sampled_policy))
    _, reward_metrics = style_reward(
        logits,
        weight=config.style_reward_weight,
        epsilon=config.reward_epsilon,
        clip_max=config.reward_clip_max,
    )
    metrics = {**metrics, **reward_metrics}
    metrics["amp/replay_buffer_size"] = replay.size
    metrics["amp/feature_mean"] = jnp.mean(normalizer.mean)
    metrics["amp/feature_std"] = jnp.mean(jnp.sqrt(normalizer.var))
    metrics["amp/loss_value"] = loss_value
    new_state = AMPTrainState(
        params=params,
        optimizer_state=optimizer_state,
        normalizer=normalizer,
        replay_buffer=replay,
        step=state.step + 1,
    )
    return new_state, metrics


def run_amp_smoke(config: AMPConfig, output_dir: str | Path) -> dict[str, Any]:
    """Run a tiny AMP technical training loop and save/resume checkpoint."""
    dataset = load_processed_dataset(config.dataset_path)
    feature_dim = int(dataset.features.shape[-1])
    input_dim = feature_dim * config.window_length
    rng = jax.random.PRNGKey(0)
    model, optimizer, state = create_amp_state(rng, config, input_dim)
    features = jnp.asarray(dataset.features)
    mask = jnp.asarray(dataset.valid_frame_mask)
    counts = jnp.asarray(dataset.frame_counts)
    metrics_history = []
    for _ in range(config.updates):
        rng, expert_key, update_key = jax.random.split(rng, 3)
        expert, _, _ = sample_motion_windows(
            expert_key,
            features,
            mask,
            counts,
            batch_size=config.expert_batch_size,
            window_length=config.window_length,
            frame_stride=config.frame_stride,
            distribution="uniform_by_clip",
        )
        policy = make_policy_like_windows(expert)
        state, metrics = amp_update(update_key, model, optimizer, state, expert, policy, config)
        metrics_history.append(metrics)
    out = Path(output_dir)
    checkpoint_dir = out / "amp_checkpoint"
    metadata = {
        "dataset_path": config.dataset_path,
        "feature_config_path": config.feature_config_path,
        "feature_layout": dataset.feature_layout,
        "motion_manifest_hash": dataset.metadata.get("manifest", {}).get("manifest_sha256"),
        "feature_config_hash": dataset.metadata.get("manifest", {}).get("feature_config", {}).get("sha256"),
        "xml_hash": dataset.metadata.get("target", {}).get("xml_sha256"),
    }
    save_amp_checkpoint(checkpoint_dir, state, metadata)
    loaded, loaded_metadata = load_amp_checkpoint(
        checkpoint_dir,
        params_template=state.params,
        optimizer_template=state.optimizer_state,
    )
    return {
        "updates": config.updates,
        "feature_dim": feature_dim,
        "window_shape": [config.window_length, feature_dim],
        "final_metrics": metrics_history[-1],
        "checkpoint_dir": str(checkpoint_dir),
        "resume_step": loaded.step,
        "resume_replay_size": int(loaded.replay_buffer.size),
        "metadata_xml_hash": loaded_metadata.get("xml_hash"),
    }
