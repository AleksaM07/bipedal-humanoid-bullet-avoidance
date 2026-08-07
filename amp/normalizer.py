"""Running normalizer shared by expert and policy AMP features."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct


@struct.dataclass
class RunningNormalizer:
    """Mean/variance/count state."""

    mean: jax.Array
    var: jax.Array
    count: jax.Array


def init_normalizer(feature_dim: int) -> RunningNormalizer:
    """Initialize normalizer state."""
    return RunningNormalizer(
        mean=jnp.zeros((feature_dim,), dtype=jnp.float32),
        var=jnp.ones((feature_dim,), dtype=jnp.float32),
        count=jnp.array(1e-4, dtype=jnp.float32),
    )


def update_normalizer(state: RunningNormalizer, batch: jax.Array) -> RunningNormalizer:
    """Update running mean/variance from batch shaped [..., F]."""
    flat = batch.reshape((-1, batch.shape[-1]))
    batch_mean = jnp.mean(flat, axis=0)
    batch_var = jnp.var(flat, axis=0)
    batch_count = jnp.asarray(flat.shape[0], dtype=jnp.float32)
    delta = batch_mean - state.mean
    total = state.count + batch_count
    mean = state.mean + delta * batch_count / total
    m_a = state.var * state.count
    m_b = batch_var * batch_count
    m2 = m_a + m_b + jnp.square(delta) * state.count * batch_count / total
    var = m2 / total
    return RunningNormalizer(mean=mean, var=var, count=total)


def normalize(state: RunningNormalizer, batch: jax.Array, eps: float = 1e-6) -> jax.Array:
    """Normalize batch using shared state."""
    return (batch - state.mean) / jnp.sqrt(state.var + eps)
