"""AMP discriminator loss and style reward."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import optax


def flatten_windows(windows: jax.Array) -> jax.Array:
    """Flatten [B, T, F] windows to [B, T*F]."""
    return windows.reshape((windows.shape[0], -1))


def gradient_penalty(
    apply_fn,
    params: Any,
    expert_flat: jax.Array,
    policy_flat: jax.Array,
) -> jax.Array:
    """AMP-style gradient penalty around expert samples."""

    def score_sum(x):
        return jnp.sum(apply_fn(params, x))

    grads = jax.grad(score_sum)(expert_flat)
    del policy_flat
    return jnp.mean(jnp.sum(jnp.square(grads), axis=-1))


def discriminator_loss(
    apply_fn,
    params: Any,
    expert_windows: jax.Array,
    policy_windows: jax.Array,
    *,
    gradient_penalty_weight: float,
    weight_decay: float,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Binary discriminator loss with expert label 1 and policy label 0."""
    expert_flat = flatten_windows(expert_windows)
    policy_flat = flatten_windows(policy_windows)
    expert_logits = apply_fn(params, expert_flat)
    policy_logits = apply_fn(params, policy_flat)
    expert_loss = jnp.mean(optax.sigmoid_binary_cross_entropy(expert_logits, jnp.ones_like(expert_logits)))
    policy_loss = jnp.mean(optax.sigmoid_binary_cross_entropy(policy_logits, jnp.zeros_like(policy_logits)))
    gp = gradient_penalty(apply_fn, params, expert_flat, policy_flat)
    l2 = sum(jnp.sum(jnp.square(x)) for x in jax.tree_util.tree_leaves(params))
    total = expert_loss + policy_loss + gradient_penalty_weight * gp + weight_decay * l2
    expert_score = jax.nn.sigmoid(expert_logits)
    policy_score = jax.nn.sigmoid(policy_logits)
    metrics = {
        "amp/discriminator_loss": total,
        "amp/expert_loss": expert_loss,
        "amp/policy_loss": policy_loss,
        "amp/gradient_penalty": gp,
        "amp/expert_score_mean": jnp.mean(expert_score),
        "amp/policy_score_mean": jnp.mean(policy_score),
        "amp/expert_accuracy": jnp.mean(expert_score > 0.5),
        "amp/policy_accuracy": jnp.mean(policy_score < 0.5),
        "amp/nonfinite_count": jnp.sum(~jnp.isfinite(expert_logits)) + jnp.sum(~jnp.isfinite(policy_logits)),
    }
    return total, metrics


def style_reward(
    logits: jax.Array,
    *,
    weight: float,
    epsilon: float = 1e-4,
    clip_max: float = 10.0,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Transform discriminator logits into finite AMP style reward."""
    probability = jnp.clip(jax.nn.sigmoid(logits), epsilon, 1.0 - epsilon)
    raw = -jnp.log(jnp.maximum(1.0 - probability, epsilon))
    raw = jnp.clip(raw, 0.0, clip_max)
    weighted = weight * raw
    return weighted, {
        "amp/style_reward_raw": jnp.mean(raw),
        "amp/style_reward_weighted": jnp.mean(weighted),
    }
