"""Static-shape JAX replay buffer for AMP policy windows."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct


@struct.dataclass
class ReplayBufferState:
    """Circular replay buffer state."""

    data: jax.Array
    index: jax.Array
    size: jax.Array


def create_replay_buffer(capacity: int, window_length: int, feature_dim: int) -> ReplayBufferState:
    """Create an empty static-shape replay buffer."""
    return ReplayBufferState(
        data=jnp.zeros((capacity, window_length, feature_dim), dtype=jnp.float32),
        index=jnp.array(0, dtype=jnp.int32),
        size=jnp.array(0, dtype=jnp.int32),
    )


def insert_batch(state: ReplayBufferState, batch: jax.Array) -> ReplayBufferState:
    """Insert a batch into the circular buffer."""
    capacity = state.data.shape[0]
    batch_size = batch.shape[0]
    indices = (state.index + jnp.arange(batch_size, dtype=jnp.int32)) % capacity
    data = state.data.at[indices].set(batch)
    size = jnp.minimum(state.size + batch_size, capacity)
    index = (state.index + batch_size) % capacity
    return ReplayBufferState(data=data, index=index, size=size)


def sample_batch(
    state: ReplayBufferState,
    rng: jax.Array,
    batch_size: int,
) -> jax.Array:
    """Sample a static batch, supporting cold start by sampling initialized zeros too."""
    limit = jnp.maximum(state.size, 1)
    indices = jax.random.randint(rng, (batch_size,), 0, limit)
    return state.data[indices]
